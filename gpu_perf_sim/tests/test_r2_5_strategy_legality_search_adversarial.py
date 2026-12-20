"""Permanent adversarial regression suite for Astra R2 Forensic Audit P0-1, P0-2, P0-3, P0-4, P0-8
and R3-ready TaskMapping / AccessRelation geometry invariants.

100% CPU-only. Every single Astra P0 attack vector is reproduced and verified here.
"""

from __future__ import annotations

from dataclasses import replace
import importlib.util
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from gpu_perf_sim.analysis import analyze_workload
from gpu_perf_sim.op_sim.predict import simulate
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
    ReductionAssociationContract,
)
from gpu_perf_sim.op_sim.profile import CompiledProfile, HardwareProfile, compile_profile
from gpu_perf_sim.op_sim.residency import evaluate_residency
from gpu_perf_sim.op_sim.specs import ExecutionContext, TemporaryAllocation
from gpu_perf_sim.search import search_candidates, simulate_workload
from gpu_perf_sim.spec import (
    Axis,
    Collective,
    ConstInt,
    ConstVal,
    Domain,
    DType,
    LetBinding,
    Load,
    LogicalMesh,
    NumericalContract,
    Ownership,
    Prev,
    Reduce,
    Scan,
    SegmentedAxis,
    StateAt,
    StateSlot,
    StoreOutput,
    TensorView,
    Unary,
    Var,
    WorkloadBinding,
    WorkloadSpec,
    ax,
)
from gpu_perf_sim.strategy import (
    DISTRIBUTED_UNSUPPORTED_MSG,
    AlgebraicCertificate,
    EnumerationCertificate,
    LocalFacts,
    LoweredCandidate,
    Rewrite,
    RewriteSite,
    SiteId,
    ValuePort,
    canonical_plan_signature,
    discover_local_rewrites,
    extract_rewrite_sites,
    lower_workload_to_plans,
    register_local_rule,
    registered_local_rule_ids,
    verify_plan_legality,
    verify_rewrite_certificate,
)
from gpu_perf_sim.strategy.legality import (
    compute_legality_certificate_digest,
    compute_structural_plan_digest,
)
_STRAT_TEST_PATH = Path(__file__).resolve().parent / "test_strategy_lowering_legality.py"
_STRAT_TEST_SPEC = importlib.util.spec_from_file_location("_strat_test_mod", _STRAT_TEST_PATH)
assert _STRAT_TEST_SPEC is not None and _STRAT_TEST_SPEC.loader is not None
_STRAT_TEST_MOD = importlib.util.module_from_spec(_STRAT_TEST_SPEC)
_STRAT_TEST_SPEC.loader.exec_module(_STRAT_TEST_MOD)
_build_seven_diverse_workloads = _STRAT_TEST_MOD._build_seven_diverse_workloads

_GATE2_PATH = Path(__file__).resolve().parent / "test_gate2_purity.py"
_GATE2_SPEC = importlib.util.spec_from_file_location("_gate2_purity_r25_adv", _GATE2_PATH)
assert _GATE2_SPEC is not None and _GATE2_SPEC.loader is not None
_GATE2_MOD = importlib.util.module_from_spec(_GATE2_SPEC)
_GATE2_SPEC.loader.exec_module(_GATE2_MOD)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_GPU_PERF_SIM = REPO_ROOT / "src" / "gpu_perf_sim"
C550_PROFILE_PATH = REPO_ROOT / "profiles" / "metax" / "c550_hw_profile_v1_1.json"


@pytest.fixture(scope="module")
def c550_hw() -> HardwareProfile:
    return HardwareProfile.from_json(C550_PROFILE_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def c550_compiled(c550_hw: HardwareProfile) -> CompiledProfile:
    return compile_profile(c550_hw)


@pytest.fixture(scope="module")
def default_ctx() -> ExecutionContext:
    return ExecutionContext(
        context_id="r2_5_adversarial_ctx",
        timing_mode="stream_amortized",
        cache_protocol="rotate_all",
    )


# ===========================================================================
# 1. P0-1: ALPHA-RENAMING PREFIX ATTACK (XX/X vs Z/X) & CERTIFICATE VERIFIER
# ===========================================================================


def test_1_p0_1_alpha_renaming_prefix_attack_xx_x_vs_z_x(
    c550_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra P0-1 Attack: Two independent FP32 row reductions in one workload where
    `XX` (or `Z`) has `order="permutable"` and `X` has `order="fixed"`.
    Lowering MUST NEVER split fixed-order `X` regardless of whether the sibling is named `XX` or `Z`!
    """

    def _make_dual_reduction_spec(perm_name: str) -> WorkloadSpec:
        return WorkloadSpec(
            name=f"dual_reduction_{perm_name}_and_X",
            axes=(Axis("i", 64), Axis("k", 2048)),
            tensors=(
                TensorView("A", (64, 2048), DType.FP32, "input"),
                TensorView("B", (64, 2048), DType.FP32, "input"),
                TensorView(perm_name, (64,), DType.FP32, "output"),
                TensorView("X", (64,), DType.FP32, "output"),
            ),
            body=(
                StoreOutput(
                    perm_name,
                    (ax("i"),),
                    Reduce("k", "sum", Load("A", (ax("i"), ax("k"))), order="permutable"),
                    Domain(("i",)),
                ),
                StoreOutput(
                    "X",
                    (ax("i"),),
                    Reduce("k", "sum", Load("B", (ax("i"), ax("k"))), order="fixed"),
                    Domain(("i",)),
                ),
            ),
            numerics=NumericalContract.standard(
                DType.FP32,
                DType.FP32,
                allow_reassociation=True,
                allow_split_reduction=True,
            ),
        )

    aw_xx = analyze_workload(_make_dual_reduction_spec("XX"))
    aw_z = analyze_workload(_make_dual_reduction_spec("Z"))

    res_xx = lower_workload_to_plans(aw_xx, c550_hw, default_ctx, explore_all=True)
    res_z = lower_workload_to_plans(aw_z, c550_hw, default_ctx, explore_all=True)

    assert res_xx.total_unique_legal > 0
    assert res_xx.total_unique_legal == res_z.total_unique_legal
    assert [c.canonical_signature for c in res_xx.candidates] == [
        c.canonical_signature for c in res_z.candidates
    ]

    # Verify permutable sibling DOES have split-reduction plans, while fixed-order `X` has ZERO splits!
    for perm_name, aw_cur, res_cur in (("XX", aw_xx, res_xx), ("Z", aw_z, res_z)):
        perm_splits = 0
        x_splits = 0
        for cand in res_cur.candidates:
            for kp in cand.plan.kernels:
                if kp.role in ("reduction_pass1", "reduction_pass2"):
                    if "X" in kp.produced_tensors:
                        x_splits += 1
                    if perm_name in kp.produced_tensors:
                        perm_splits += 1
                if kp.grid.task_mapping is not None and kp.grid.task_mapping.split_factor > 1:
                    reads_in_kp = {
                        acc.allocation_id
                        for ph in kp.all_phases
                        for acc in ph.memory_accesses
                        if acc.direction == "read"
                    }
                    assert "B" not in reads_in_kp, f"Fixed-order reduction input B illegally split in {perm_name}/X!"
        assert x_splits == 0, f"Fixed-order output X was illegally split ({x_splits} times)!"
        assert perm_splits > 0, f"Permutable output {perm_name} should still admit legal split plans!"

        # Furthermore, forging a split-reduction on fixed-order `X` by swapping B/X onto XX's split kernels MUST FAIL legality!
        split_cand = next(c for c in res_cur.candidates if c.plan.num_kernels == 3)
        # In a 3-kernel plan, kernels[0..1] split `perm_name` and kernels[2] computes `X`.
        # Forging kernels[0..1] to read B and write X (and kernels[2] to read A and write perm_name) must be rejected!
        k_p1, k_p2, k_single = split_cand.plan.kernels

        def _swap_alloc(id_str: str) -> str:
            if id_str == "A":
                return "B"
            if id_str == "B":
                return "A"
            if id_str == perm_name:
                return "X"
            if id_str == "X":
                return perm_name
            return id_str

        def _swap_kernel(kp: KernelPlan) -> KernelPlan:
            def _swap_phases(phases: Tuple[LoopPhase, ...]) -> Tuple[LoopPhase, ...]:
                out_p: List[LoopPhase] = []
                for ph in phases:
                    new_mems = tuple(
                        replace(
                            m,
                            allocation_id=_swap_alloc(m.allocation_id),
                            access_relation=(
                                replace(m.access_relation, allocation_id=_swap_alloc(m.access_relation.allocation_id))
                                if m.access_relation is not None
                                else None
                            ),
                        )
                        for m in ph.memory_accesses
                    )
                    out_p.append(replace(ph, memory_accesses=new_mems))
                return tuple(out_p)

            return replace(
                kp,
                loop_phases=_swap_phases(kp.loop_phases),
                epilogue_phases=_swap_phases(kp.epilogue_phases),
                produced_tensors=tuple(_swap_alloc(t) for t in kp.produced_tensors),
            )

        forged_plan = replace(
            split_cand.plan,
            kernels=(_swap_kernel(k_p1), _swap_kernel(k_p2), _swap_kernel(k_single)),
            output_producer_events=tuple(
                (_swap_alloc(t), kid, pid) for t, kid, pid in split_cand.plan.output_producer_events
            ),
            realization_obligations=(),
        )
        cert_forged = verify_plan_legality(
            aw_cur,
            forged_plan,
            c550_hw,
            default_ctx,
            applied_rewrites=split_cand.applied_rewrites,
            rewrite_sites=res_cur.rewrite_sites_by_id,
        )
        assert not cert_forged.is_legal
        assert any(
            "fixed-order" in v.lower() or "split-reduction" in v.lower()
            for v in cert_forged.violations
        )


def test_2_p0_1_verify_rewrite_certificate_rejects_forged_rewrites() -> None:
    """Astra P0-1 Attack: `verify_rewrite_certificate` MUST inspect `rewrite` (never `_ = rewrite`)
    and reject empty port maps, bogus replacement_kind, mismatched site_id, and empty obligations!
    """
    spec = WorkloadSpec(
        name="cert_check_contraction",
        axes=(Axis("m", 32), Axis("n", 32), Axis("k", 64)),
        tensors=(
            TensorView("A", (32, 64), DType.BF16, "input"),
            TensorView("B", (32, 64), DType.BF16, "input"),
            TensorView("C", (32, 32), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "C",
                (ax("m"), ax("n")),
                Reduce(
                    "k",
                    "sum",
                    Unary("cast", Load("A", (ax("m"), ax("k"))), DType.FP32)
                    * Unary("cast", Load("B", (ax("n"), ax("k"))), DType.FP32),
                ),
                Domain(("m", "n")),
            ),
        ),
        numerics=NumericalContract.standard(DType.BF16, DType.FP32),
    )
    sites, _, _ = extract_rewrite_sites(analyze_workload(spec))
    assert len(sites) == 1
    site = sites[0]
    assert isinstance(site.site_id, SiteId)

    rws = discover_local_rewrites(site)
    valid_rw = next(rw for rw in rws if rw.rule_id == "reduction_reassociation")
    assert verify_rewrite_certificate(site, valid_rw) == (True, ())

    # (a) Empty port_mapping -> REJECT
    ok_empty_pm, r_empty_pm = verify_rewrite_certificate(site, replace(valid_rw, port_mapping={}))
    assert not ok_empty_pm and any("port_mapping" in msg for msg in r_empty_pm)

    # (b) Bogus / missing output port in port_mapping -> REJECT
    ok_bad_pm, r_bad_pm = verify_rewrite_certificate(
        site,
        replace(valid_rw, port_mapping={"A": "A", "B": "B", "bogus_port": "C"}),
    )
    assert not ok_bad_pm and any("port_mapping" in msg for msg in r_bad_pm)

    # (c) Bogus replacement_kind -> REJECT
    ok_bad_rk, r_bad_rk = verify_rewrite_certificate(
        site,
        replace(valid_rw, replacement_kind="forged_nonexistent_replacement"),
    )
    assert not ok_bad_rk and any("replacement_kind" in msg for msg in r_bad_rk)

    # (d) Mismatched site_id -> REJECT
    other_sid = SiteId(statement_index=99, expression_path=("contraction", "0"), binder_id="k", result_port="C")
    ok_bad_sid, r_bad_sid = verify_rewrite_certificate(site, replace(valid_rw, site_id=other_sid))
    assert not ok_bad_sid and any("site_id" in msg for msg in r_bad_sid)

    # (e) Empty obligations or empty premises -> REJECT
    empty_obl_proof = AlgebraicCertificate(
        rule_id=valid_rw.proof.rule_id,
        law_name=valid_rw.proof.law_name,
        premises=valid_rw.proof.premises,
        obligations=(),
    )
    ok_empty_obl, r_empty_obl = verify_rewrite_certificate(site, replace(valid_rw, proof=empty_obl_proof))
    assert not ok_empty_obl and any("obligations" in msg for msg in r_empty_obl)


# ===========================================================================
# 2. P0-2: COMPLETE PHYSICAL REALIZATION COVERAGE ATTACKS
# ===========================================================================


def test_3_p0_2_deleted_loop_phases_mutation_on_4096_rejected(
    c550_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra P0-2 Attack #1: Deleting `loop_phases=()` on a 4096^3 contraction plan leaves
    only the epilogue output write (0 input reads, 0 MACs) and MUST be REJECTED by `verify_plan_legality`!
    """
    spec_4096 = dict((t, (s, b)) for t, s, b in _build_seven_diverse_workloads())["dense_4096"][0]
    aw = analyze_workload(spec_4096)
    res = lower_workload_to_plans(aw, c550_hw, default_ctx, max_candidates=4)
    cand = next(c for c in res.candidates if c.plan.num_kernels == 1)

    kp0 = cand.plan.kernels[0]
    gutted_plan = replace(cand.plan, kernels=(replace(kp0, loop_phases=()),))
    cert = verify_plan_legality(
        aw,
        gutted_plan,
        c550_hw,
        default_ctx,
        applied_rewrites=cand.applied_rewrites,
        rewrite_sites=res.rewrite_sites_by_id,
    )
    assert not cert.is_legal
    joined = " | ".join(cert.violations)
    assert "A" in joined and "B" in joined
    assert "contraction" in joined.lower() or "physical_phase_id" in joined


def test_4_p0_2_two_contraction_region_realizes_both_and_rejects_drop(
    c550_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra P0-2 Attack #2: `C[m,n] = sum_k A[m,k]*B[n,k] + sum_k D[m,k]*E[n,k]` at 4096^3
    MUST realize 100% of BOTH contractions (`274,877,906,944` FLOPs) and all 4 operand reads (`A, B, D, E`)!
    """
    n_dim = 4096
    spec_2con = WorkloadSpec(
        name="two_contraction_sum_4096",
        axes=(Axis("m", n_dim), Axis("n", n_dim), Axis("k", n_dim)),
        tensors=(
            TensorView("A", (n_dim, n_dim), DType.BF16, "input"),
            TensorView("B", (n_dim, n_dim), DType.BF16, "input"),
            TensorView("D", (n_dim, n_dim), DType.BF16, "input"),
            TensorView("E", (n_dim, n_dim), DType.BF16, "input"),
            TensorView("C", (n_dim, n_dim), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "C",
                (ax("m"), ax("n")),
                Reduce(
                    "k",
                    "sum",
                    Unary("cast", Load("A", (ax("m"), ax("k"))), DType.FP32)
                    * Unary("cast", Load("B", (ax("n"), ax("k"))), DType.FP32),
                )
                + Reduce(
                    "k",
                    "sum",
                    Unary("cast", Load("D", (ax("m"), ax("k"))), DType.FP32)
                    * Unary("cast", Load("E", (ax("n"), ax("k"))), DType.FP32),
                ),
                Domain(("m", "n")),
            ),
        ),
        numerics=NumericalContract.standard(DType.BF16, DType.FP32),
    )
    aw = analyze_workload(spec_2con)
    assert len(aw.contractions) == 2
    expected_total_flops = 4.0 * float(n_dim**3)  # 274,877,906,944.0

    res = lower_workload_to_plans(aw, c550_hw, default_ctx, max_candidates=16)
    assert res.total_unique_legal >= 4

    wave_w = c550_hw.wave_width or 64
    for cand in res.candidates:
        read_allocs = {
            acc.allocation_id
            for kp in cand.plan.kernels
            for ph in kp.all_phases
            for acc in ph.memory_accesses
            if acc.direction in ("read", "staged_global_to_shared")
        }
        assert {"A", "B", "D", "E"} <= read_allocs

        total_flops = 0.0
        for kp in cand.plan.kernels:
            waves = max(1, kp.grid.threads_per_cta // wave_w)
            ctas = kp.grid.productive_ctas
            for ph in kp.loop_phases:
                for grp in ph.instructions:
                    if grp.unit_kind == "matrix_math_op" or grp.op_class == "fma":
                        mult = float(wave_w) if grp.unit_kind == "lane_step" else 1.0
                        total_flops += float(ctas * ph.iterations * waves) * grp.count_per_wave * mult
        assert total_flops >= expected_total_flops

    # Dropping the 2nd contraction's LoopPhase (cutting FLOPs to 137.44B and dropping D, E) MUST BE REJECTED!
    cand0 = next(c for c in res.candidates if len(c.plan.kernels[0].loop_phases) == 2)
    kp0 = cand0.plan.kernels[0]
    half_plan = replace(
        cand0.plan,
        kernels=(replace(kp0, loop_phases=(kp0.loop_phases[0],)),) + cand0.plan.kernels[1:],
        realization_obligations=(),
    )
    cert_half = verify_plan_legality(aw, half_plan, c550_hw, default_ctx)
    assert not cert_half.is_legal


def test_5_p0_2_unilateral_reduction_axis_realized_and_verified(
    c550_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra P0-2 Attack #4: `Y[i,j] = sum_{k=0..3, q=0..2} A[i,k] * B[k,q,j]` (`i=6, j=8, k=4, q=3`)
    has reduction extent `4 * 3 = 12` (`576` MACs = `1,152` FLOPs), NEVER omitting unilateral `q` (`192` MACs)!
    """
    spec_kq = WorkloadSpec(
        name="unilateral_fold_axis_contraction",
        axes=(Axis("i", 6), Axis("j", 8), Axis("k", 4), Axis("q", 3)),
        tensors=(
            TensorView("A", (6, 4), DType.FP32, "input"),
            TensorView("B", (4, 3, 8), DType.FP32, "input"),
            TensorView("Y", (6, 8), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Y",
                (ax("i"), ax("j")),
                Reduce(
                    ("k", "q"),
                    "sum",
                    Load("A", (ax("i"), ax("k"))) * Load("B", (ax("k"), ax("q"), ax("j"))),
                ),
                Domain(("i", "j")),
            ),
        ),
        numerics=NumericalContract(),
    )
    aw = analyze_workload(spec_kq)
    res = lower_workload_to_plans(aw, c550_hw, default_ctx, max_candidates=8)
    assert res.total_unique_legal > 0

    wave_w = c550_hw.wave_width or 64
    cand0 = res.candidates[0]
    for obl in cand0.plan.realization_obligations:
        assert obl.required_reduction_points == 12
        assert math.isclose(obl.expected_min_compute_ops, 1152.0, rel_tol=1e-9)

    # Mutate compute ops down to 1/3 (384 FLOPs = 192 MACs, as if `q` were omitted) -> REJECTED!
    kp0 = cand0.plan.kernels[0]
    ph0 = kp0.loop_phases[0]
    shrunk_insts = tuple(replace(g, count_per_wave=g.count_per_wave / 3.0) for g in ph0.instructions)
    omitted_q_plan = replace(
        cand0.plan,
        kernels=(replace(kp0, loop_phases=(replace(ph0, instructions=shrunk_insts),)),) + cand0.plan.kernels[1:],
        realization_obligations=(),
    )
    cert_bad = verify_plan_legality(aw, omitted_q_plan, c550_hw, default_ctx)
    assert not cert_bad.is_legal
    assert any("contraction" in v.lower() for v in cert_bad.violations)
    _ = wave_w


def test_6_p0_2_non_sum_split_reduction_uses_matching_merge_op_and_rejects_add(
    c550_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra P0-2 Attack #3: Split `max` / `min` reduction MUST emit matching merge combine op
    and `verify_plan_legality` MUST reject a pass-2 merge kernel using `add`!
    """
    for comb_op in ("max", "min"):
        spec_mm = WorkloadSpec(
            name=f"split_{comb_op}_reduction",
            axes=(Axis("r", 128), Axis("c", 2048)),
            tensors=(
                TensorView("X", (128, 2048), DType.FP32, "input"),
                TensorView("Y", (128,), DType.FP32, "output"),
            ),
            body=(
                StoreOutput(
                    "Y",
                    (ax("r"),),
                    Reduce("c", comb_op, Load("X", (ax("r"), ax("c"))), order="permutable"),
                    Domain(("r",)),
                ),
            ),
            numerics=NumericalContract(allow_reassociation=True, allow_split_reduction=True),
        )
        aw = analyze_workload(spec_mm)
        res = lower_workload_to_plans(aw, c550_hw, default_ctx, explore_all=True)
        split_cands = [c for c in res.candidates if c.plan.num_kernels == 2]
        assert len(split_cands) >= 2

        sc0 = split_cands[0]
        merge_kp = sc0.plan.kernels[1]
        assert merge_kp.role == "reduction_pass2"
        merge_insts = merge_kp.loop_phases[0].instructions
        assert any(g.resource_hint == f"combine:{comb_op}" for g in merge_insts)
        assert not any(g.op_class == "add" for g in merge_insts)

        # Mutate pass-2 merge instruction to `add` -> MUST be REJECTED!
        bad_merge_inst = InstructionGroup(
            group_id="wrong_sum_merge",
            op_class="add",
            count_per_wave=4.0,
            unit_kind="lane_step",
            dtype="fp32",
            resource_hint="combine:sum",
        )
        bad_ph = replace(merge_kp.loop_phases[0], instructions=(bad_merge_inst,))
        bad_plan = replace(
            sc0.plan,
            kernels=(sc0.plan.kernels[0], replace(merge_kp, loop_phases=(bad_ph,))),
        )
        cert_bad = verify_plan_legality(
            aw,
            bad_plan,
            c550_hw,
            default_ctx,
            applied_rewrites=sc0.applied_rewrites,
            rewrite_sites=res.rewrite_sites_by_id,
        )
        assert not cert_bad.is_legal
        assert any(comb_op in v for v in cert_bad.violations)


def test_7_p0_2_all_empty_segmented_contraction_plus_live_scan_succeeds(
    c550_compiled: CompiledProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra P0-2 Attack #5: An all-empty `(0,0,0,0)` segmented contraction paired with a live 32-step
    `Scan` in the same workload MUST succeed (`>0` legal plans) via per-region emptiness evaluation!
    """
    seg_spec, _ = dict((t, (s, b)) for t, s, b in _build_seven_diverse_workloads())[
        "segmented_and_multislot_scan"
    ]
    all_empty_bind = WorkloadBinding(segment_lengths={"s": (0, 0, 0, 0)})

    res = simulate_workload(seg_spec, c550_compiled, default_ctx, binding=all_empty_bind)
    assert res.lowering_result is not None
    assert res.lowering_result.total_unique_legal >= 3
    assert res.operator_result.support_status == "supported"
    assert res.operator_result.T_hw_attainable_us is not None and res.operator_result.T_hw_attainable_us > 0.0
    assert res.selected_evaluated_plan is not None
    # Kernel 0 is the 0-productive-CTA empty region; Kernel 1 is the live 32-step Scan!
    k_prods = [kp.grid.productive_ctas for kp in res.selected_evaluated_plan.plan.kernels]
    assert 0 in k_prods and any(p > 0 for p in k_prods)


# ===========================================================================
# 3. P0-4: PHYSICAL SCHEDULE REALIZATION (REGISTERS, GEOMETRY, STENCIL, INT4, DAG)
# ===========================================================================


def test_8_p0_4_unclipped_256x256_on_256_threads_overflows_registers_and_is_rejected(
    c550_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra P0-4 Attack #1: `256x256` FP32-accum tile on `256` threads requires `256` accumulator
    VGPRs/lane (plus fragments + index/control > 256 limit -> `0` CTAs/CU) and MUST NEVER be clipped
    or accepted by `verify_plan_legality`!
    """
    spec_4096 = replace(
        dict((t, (s, b)) for t, s, b in _build_seven_diverse_workloads())["dense_4096"][0],
        numerics=NumericalContract.standard(DType.BF16, DType.FP32, allow_split_reduction=False),
    )
    aw = analyze_workload(spec_4096)
    res = lower_workload_to_plans(aw, c550_hw, default_ctx, explore_all=True)

    # Zero legal candidates may have (256, 256) @ <= 256 threads!
    for cand in res.candidates:
        p0 = cand.strategy_params["region_0"]
        if (p0["tile_m"], p0["tile_n"]) == (256, 256):
            assert p0["threads"] >= 512
            assert cand.plan.kernels[0].live_values.accumulator_words == (256 * 256) // p0["threads"]

    # Take a valid (256, 256) @ 512 threads candidate and mutate threads -> 256 with unclipped accumulator_words=256!
    cand_512 = next(
        c
        for c in res.candidates
        if (c.strategy_params["region_0"]["tile_m"], c.strategy_params["region_0"]["tile_n"]) == (256, 256)
        and c.plan.num_kernels == 1
    )
    kp_512 = cand_512.plan.kernels[0]
    unclipped_live_256 = replace(kp_512.live_values, accumulator_words=256)
    grid_256 = replace(kp_512.grid, threads_per_cta=256)

    res_eval = evaluate_residency(grid_256, unclipped_live_256, c550_hw)
    assert res_eval.capacity_blocks_per_cu == 0
    assert res_eval.spill_risk is True

    overflow_plan = replace(
        cand_512.plan,
        kernels=(replace(kp_512, grid=grid_256, live_values=unclipped_live_256),),
    )
    cert_ovf = verify_plan_legality(aw, overflow_plan, c550_hw, default_ctx)
    assert not cert_ovf.is_legal
    assert any(
        "exceeds hardware residency capacity" in v.lower() or "capacity_blocks_per_cu=0" in v
        for v in cert_ovf.violations
    )


def test_9_p0_4_dense_4096_bf16_winner_physically_realizable_and_geometry_consistent(
    c550_compiled: CompiledProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra P0-4 Attack #2: 4096^3 BF16 winner is physically realizable (`capacity_blocks_per_cu >= 1`,
    zero register clipping), `A[m,k]`/`B[n,k]` multi-row accesses declare `strided` when
    `row_pitch_bytes > cta_contiguous_span_bytes`, and staged plans emit `shared_service_bytes > 0`!
    """
    spec_4096 = dict((t, (s, b)) for t, s, b in _build_seven_diverse_workloads())["dense_4096"][0]
    res = simulate_workload(spec_4096, c550_compiled, default_ctx)

    assert res.selected_evaluated_plan is not None
    assert res.lowering_result is not None
    win_plan = res.selected_evaluated_plan.plan
    win_cand = next(c for c in res.lowering_result.candidates if c.plan.plan_id == win_plan.plan_id)
    p0 = win_cand.strategy_params["region_0"]

    kp0 = win_plan.kernels[0]
    expected_acc = math.ceil((p0["tile_m"] * p0["tile_n"]) / float(kp0.grid.threads_per_cta))
    assert kp0.live_values.accumulator_words == expected_acc
    res_win = evaluate_residency(kp0.grid, kp0.live_values, c550_compiled.hw)
    assert res_win.capacity_blocks_per_cu >= 1
    assert res_win.spill_risk is False

    # Verify non-contiguous multi-row geometry on A/B (`row_pitch_bytes == 8192 > cta_contiguous_span_bytes`)
    for acc in kp0.loop_phases[0].memory_accesses:
        if acc.allocation_id in ("A", "B") and acc.direction in ("read", "staged_global_to_shared"):
            if acc.row_pitch_bytes > acc.cta_contiguous_span_bytes:
                assert acc.lane_address_pattern == "strided"

    # Compare matched direct vs staged candidate on the same (128, 128, 32) @ 256 threads tile:
    staged_cand = next(
        c
        for c in res.lowering_result.candidates
        if c.strategy_params["region_0"]["staging_mode"] == "async_global_to_shared"
        and c.plan.num_kernels == 1
    )
    direct_cand = next(
        c
        for c in res.lowering_result.candidates
        if c.strategy_params["region_0"]["staging_mode"] is None
        and c.strategy_params["region_0"]["threads"] >= 256
        and c.plan.num_kernels == 1
    )

    sim_staged = simulate(
        res.lowering_result.operator_spec,
        c550_compiled.hw,
        default_ctx,
        candidate_plans=[staged_cand.plan],
    )
    assert sim_staged.resource_usage.shared_service_bytes > 0

    # Winner itself uses shared-memory staging when amortizing multi-wave tile reads
    if p0["staging_mode"] is not None:
        assert res.operator_result.resource_usage.shared_service_bytes > 0

    ph_direct = direct_cand.plan.kernels[0].loop_phases[0]
    assert all(
        acc.access_relation is not None and acc.access_relation.movement_contract == "direct_register"
        for acc in ph_direct.memory_accesses
        if acc.allocation_id in ("A", "B")
    )


def test_10_p0_4_stencil_2d_exact_100_distinct_elements_400_bytes(
    c550_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra P0-4 Attack #5: Strided/dilated 2D stencil (`s=2, d=2, K=3, T=8`, FP32) touches
    `U = {2*i + 2*j : 0 <= i < 8, 0 <= j < 3} = {0, 2, ..., 18}` (`|U| = 10` -> `10x10 = 100`
    distinct elements = `400 B`), NEVER `19x19 = 361` (`1,444 B`)!
    """
    stencil_spec = dict((t, (s, b)) for t, s, b in _build_seven_diverse_workloads())["stencil_2d"][0]
    aw = analyze_workload(stencil_spec)
    res = lower_workload_to_plans(aw, c550_hw, default_ctx, explore_all=True)

    t8_cands = [
        c
        for c in res.candidates
        if c.plan.kernels[0].grid.task_mapping is not None
        and c.plan.kernels[0].grid.task_mapping.tile_extents == (8, 8)
    ]
    assert len(t8_cands) >= 2

    staged_8 = next(c for c in t8_cands if c.strategy_params["region_0"]["staging_mode"] is not None)
    direct_8 = next(c for c in t8_cands if c.strategy_params["region_0"]["staging_mode"] is None)

    sig_staged = next(
        acc
        for acc in staged_8.plan.kernels[0].loop_phases[0].memory_accesses
        if acc.allocation_id == "Signal" and acc.direction == "staged_global_to_shared"
    )
    assert sig_staged.access_relation is not None
    assert sig_staged.access_relation.dim_window_extents == (19, 19)
    assert sig_staged.access_relation.dim_distinct_counts == (10, 10)
    assert sig_staged.access_relation.cta_distinct_elements == 100
    assert sig_staged.issued_bytes_per_cta == 400  # 100 * 4 B (NOT 1,444 B!)

    sig_direct = next(
        acc
        for acc in direct_8.plan.kernels[0].loop_phases[0].memory_accesses
        if acc.allocation_id == "Signal"
    )
    assert sig_direct.issued_bytes_per_cta == 8 * 8 * 3 * 3 * 4  # 2,304 B (576 unshared taps)


def test_11_p0_4_packed_4bit_contraction_tile_hoisted_decode_accounting(
    c550_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra P0-4 Attack #4: `packed_4bit_contraction` (`M=64, N=1024, K=1024`, `67,108,864` MACs)
    decodes `PackedW` per `(N, K)` operand tile instance (`1,048,576` elements when `tile_m=64` staged),
    NEVER multiplying `BitExtract`/`SignExtend` across all `M=64` output rows (`67,108,864` per op)!
    """
    int4_spec = dict((t, (s, b)) for t, s, b in _build_seven_diverse_workloads())[
        "packed_4bit_contraction"
    ][0]
    aw = analyze_workload(int4_spec)
    res = lower_workload_to_plans(aw, c550_hw, default_ctx, max_candidates=64)

    staged_tm64 = next(
        c
        for c in res.candidates
        if c.strategy_params["region_0"]["staging_mode"] is not None
        and c.strategy_params["region_0"]["tile_m"] == 64
        and c.strategy_params["region_0"]["split_k"] == 1
        and c.strategy_params["region_0"]["engine"] != "simt"
    )
    kp = staged_tm64.plan.kernels[0]
    ph = kp.loop_phases[0]
    wave_w = c550_hw.wave_width or 64
    waves = max(1, kp.grid.threads_per_cta // wave_w)
    unpack_grp = next(g for g in ph.instructions if g.op_class == "int32_bit_unpack")
    total_unpack_ops = float(kp.grid.productive_ctas * ph.iterations * waves) * unpack_grp.count_per_wave * float(wave_w)
    # 1,048,576 unique (n, k) elements * 2 ops (bit_extract + sign_extend) = 2,097,152 << 134,217,728!
    assert math.isclose(total_unpack_ops, 2.0 * 1024 * 1024, rel_tol=1e-6)
    assert total_unpack_ops < 5_000_000.0


def test_12_p0_4_multistmt_dag_fused_two_pass_or_retained_tile_and_rejects_fake_single_pass(
    c550_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra P0-4 Attack #3: Fused 1-kernel plan for `multistmt_dag` MUST realize either
    (a) 2-pass recomputation or (b) retained tile storage for `pre_act`, and `verify_plan_legality`
    MUST REJECT a fake single-pass 1-loop-phase fusion without retained storage!
    """
    dag_spec = dict((t, (s, b)) for t, s, b in _build_seven_diverse_workloads())["multistmt_dag"][0]
    aw = analyze_workload(dag_spec)
    res = lower_workload_to_plans(aw, c550_hw, default_ctx)

    single_k_fused = [c for c in res.candidates if c.plan.num_kernels == 1]
    assert len(single_k_fused) >= 4

    saw_two_pass = False
    saw_retained_tile = False
    for cand in single_k_fused:
        kp = cand.plan.kernels[0]
        is_two_pass = len(kp.loop_phases) >= 2 or any(
            ph.recomputation_multiplier >= 2 for ph in kp.loop_phases
        )
        ret_reg_bytes = max(0, kp.live_values.accumulator_words - 4) * kp.grid.threads_per_cta * 4
        ret_smem_bytes = kp.live_values.total_shared_bytes
        is_retained = (ret_reg_bytes + ret_smem_bytes) >= 1024 * 4
        assert is_two_pass or is_retained
        saw_two_pass = saw_two_pass or is_two_pass
        saw_retained_tile = saw_retained_tile or is_retained

    assert saw_two_pass and saw_retained_tile

    # Forge an illegal single-pass fake-fused 1-kernel plan (1 loop phase, recomputation=1, 0 retained tile!)
    base_cand = single_k_fused[0]
    kp0 = base_cand.plan.kernels[0]
    fake_live = replace(
        kp0.live_values,
        accumulator_words=2,
        fragment_words=2,
        shared_static_bytes=0,
        shared_dynamic_bytes=0,
    )
    fake_ph = replace(
        kp0.loop_phases[0],
        recomputation_multiplier=1,
        memory_accesses=tuple(
            m for m in kp0.loop_phases[0].memory_accesses if m.direction not in ("shared_read", "shared_write")
        ),
        edges=(),
    )
    # Collapse all epilogue/sweep writes into a single post-reduction phase WITHOUT second-pass reads or retained storage
    all_out_writes = tuple(
        m
        for ph in kp0.all_phases[1:]
        for m in ph.memory_accesses
        if m.direction == "write"
    )
    fake_epi = replace(
        kp0.epilogue_phases[0] if kp0.epilogue_phases else kp0.loop_phases[-1],
        iterations=1,
        recomputation_multiplier=1,
        memory_accesses=all_out_writes,
        edges=(),
    )
    fake_fused_plan = replace(
        base_cand.plan,
        kernels=(replace(kp0, live_values=fake_live, loop_phases=(fake_ph,), epilogue_phases=(fake_epi,)),),
        realization_obligations=(),
    )
    cert_fake = verify_plan_legality(
        aw,
        fake_fused_plan,
        c550_hw,
        default_ctx,
        applied_rewrites=base_cand.applied_rewrites,
        rewrite_sites=res.rewrite_sites_by_id,
    )
    assert not cert_fake.is_legal
    assert any(
        "pre-reduction" in v.lower() or "retained" in v.lower() or "second-pass" in v.lower()
        for v in cert_fake.violations
    )


# ===========================================================================
# 4. P0-3: HONEST ENUMERATION CERTIFICATE, MODE M & max_candidates=1
# ===========================================================================


def test_13_p0_3_honest_mode_m_enumeration_certificate_and_max_candidates_1(
    c550_compiled: CompiledProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra P0-3 Attack:
    1. `multistmt_dag` and `segmented_and_multislot_scan` exceed 512 legal plans (no hidden 96-plan truncation!)
       and MUST report `Mode M` (`declared_space_optimum_proven=False`).
    2. `max_candidates=1` sets `generator_complete=False` and NEVER sets `declared_space_optimum_proven=True`!
    3. `T_hw_attainable_us` is always frozen to `T_kernel_pure_us` regardless of `timing_mode`.
    """
    by_tag = dict((t, (s, b)) for t, s, b in _build_seven_diverse_workloads())

    for tag in ("multistmt_dag", "segmented_and_multislot_scan"):
        spec, bind = by_tag[tag]
        res = simulate_workload(spec, c550_compiled, default_ctx, binding=bind)
        assert res.lowering_result is not None
        ec = res.lowering_result.enumeration_certificate
        assert isinstance(ec, EnumerationCertificate)
        assert ec.generator_complete is False
        assert ec.exact_legal_count is None
        assert ec.legal_count_lower_bound >= 1024

        cov = res.search_coverage
        assert cov.search_mode == "multistart_full_physics"
        assert cov.search_completeness == "incomplete"
        assert cov.declared_space_optimum_proven is False
        assert cov.global_optimality_proven is False
        assert cov.evaluated_unique_count == 512

    # Caller passing `max_candidates=1` on `stencil_2d` (108 generated, 72 legal):
    stencil_spec, _ = by_tag["stencil_2d"]
    aw_st = analyze_workload(stencil_spec)
    low_trunc1 = lower_workload_to_plans(aw_st, c550_compiled.hw, default_ctx, max_candidates=1)
    assert low_trunc1.total_unique_legal == 1
    assert low_trunc1.enumeration_certificate is not None
    assert low_trunc1.enumeration_certificate.generator_complete is False
    assert low_trunc1.enumeration_certificate.exact_legal_count is None

    sr_trunc1 = search_candidates(
        low_trunc1.candidates,
        low_trunc1.operator_spec,
        c550_compiled,
        default_ctx,
        analyzed=aw_st,
        lowering_result=low_trunc1,
    )
    assert sr_trunc1.search_coverage.declared_space_optimum_proven is False
    assert sr_trunc1.search_coverage.global_optimality_proven is False
    assert sr_trunc1.search_coverage.search_completeness == "incomplete"

    # Verify frozen `T_hw_attainable_us == T_kernel_pure_us` across timing_modes:
    for t_mode in ("pure_kernel", "stream_amortized", "standalone_event"):
        ctx_m = ExecutionContext(context_id=f"ctx_{t_mode}", timing_mode=t_mode, cache_protocol="rotate_all")
        sr_m = simulate_workload(stencil_spec, c550_compiled, ctx_m)
        assert sr_m.operator_result.composition is not None
        assert sr_m.operator_result.T_hw_attainable_us == sr_m.operator_result.composition.timing.T_kernel_pure_us
        assert sr_m.selection_objective == t_mode


# ===========================================================================
# 5. P0-8: FAIL CLOSED ON DISTRIBUTED 8-RANK ALLREDUCE + R3 GEOMETRY + GATE-2
# ===========================================================================


def test_14_p0_8_distributed_8rank_allreduce_fails_closed_and_r3_geometry_populated(
    c550_compiled: CompiledProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra P0-8 Attack + R3-Ready Geometry:
    1. 8-rank `AllReduce` MUST fail closed (`support_status == "unsupported"`, `0` legal plans, NEVER local copy!).
    2. Batched contraction `TaskMapping.swizzle_minor_axis` keeps batch axis separate from M/N swizzle!
    3. Multi-tap stencil `AccessRelation.index_sites` preserves all signed affine tap offsets!
    4. Full Gate-2 purity scan passes with 0 violations!
    """
    mesh8 = LogicalMesh(axes=(("tp", 8),))
    rep_own = Ownership(replicated_over=("tp",))
    dist_spec = WorkloadSpec(
        name="eight_rank_allreduce_test",
        axes=(Axis("i", 4096),),
        tensors=(
            TensorView("LocalIn", (4096,), DType.FP16, "input", ownership=rep_own),
            TensorView("ReducedOut", (4096,), DType.FP16, "output", ownership=rep_own),
        ),
        body=(
            Collective(
                op="allreduce",
                input_ref="LocalIn",
                output_ref="ReducedOut",
                mesh_axis="tp",
                reduction="sum",
            ),
        ),
        numerics=NumericalContract.standard(DType.FP16, DType.FP32),
        mesh=mesh8,
    )
    aw_dist = analyze_workload(dist_spec)
    low_dist = lower_workload_to_plans(aw_dist, c550_compiled.hw, default_ctx)
    assert low_dist.total_unique_legal == 0
    assert DISTRIBUTED_UNSUPPORTED_MSG in low_dist.rejected_reasons_sample

    sim_dist = simulate_workload(dist_spec, c550_compiled, default_ctx)
    assert sim_dist.operator_result.support_status == "unsupported"
    assert sim_dist.operator_result.T_hw_attainable_us is None
    assert sim_dist.operator_result.selected_plan is None
    assert any("R5" in lim or "collective" in lim.lower() for lim in sim_dist.operator_result.limitations)

    # R3-ready batched 2D swizzle minor axis check: (b=4, m=256, n=256, k=128)
    batched_spec = WorkloadSpec(
        name="batched_swizzle_minor_axis_check",
        axes=(Axis("b", 4), Axis("m", 256), Axis("n", 256), Axis("k", 128)),
        tensors=(
            TensorView("A", (4, 256, 128), DType.BF16, "input"),
            TensorView("B", (4, 256, 128), DType.BF16, "input"),
            TensorView("C", (4, 256, 256), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "C",
                (ax("b"), ax("m"), ax("n")),
                Reduce(
                    "k",
                    "sum",
                    Unary("cast", Load("A", (ax("b"), ax("m"), ax("k"))), DType.FP32)
                    * Unary("cast", Load("B", (ax("b"), ax("n"), ax("k"))), DType.FP32),
                ),
                Domain(("b", "m", "n")),
            ),
        ),
        numerics=NumericalContract.standard(DType.BF16, DType.FP32),
    )
    low_batched = lower_workload_to_plans(
        analyze_workload(batched_spec), c550_compiled.hw, default_ctx, max_candidates=32
    )
    sw_cands = [
        c for c in low_batched.candidates if c.strategy_params["region_0"]["swizzle_order"] == "swizzle_group"
    ]
    assert len(sw_cands) >= 1
    tm_b = sw_cands[0].plan.kernels[0].grid.task_mapping
    assert tm_b is not None
    assert tm_b.task_axes == ("b", "m", "n")
    assert tm_b.swizzle_major_axis == 1
    assert tm_b.swizzle_minor_axis == 2
    # CTA 0..max for batch 0 must stay strictly within batch coord 0 before advancing batch!
    task_coords_cta1, _ = tm_b.cta_to_task_coords(1)
    assert task_coords_cta1[0] == 0

    # R3-ready multi-tap signed `index_sites` check: Y[i] = X[i] + X[i + 2] + X[i + 4]
    multitap_spec = WorkloadSpec(
        name="multitap_index_sites_check",
        axes=(Axis("i", 128),),
        tensors=(
            TensorView("X", (136,), DType.FP32, "input"),
            TensorView("Y", (128,), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Y",
                (ax("i"),),
                Load("X", (ax("i"),)) + Load("X", (ax("i") + 2,)) + Load("X", (ax("i") + 4,)),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    low_mt = lower_workload_to_plans(analyze_workload(multitap_spec), c550_compiled.hw, default_ctx)
    acc_x = next(
        acc
        for acc in low_mt.candidates[0].plan.kernels[0].loop_phases[0].memory_accesses
        if acc.allocation_id == "X"
    )
    assert acc_x.access_relation is not None
    assert len(acc_x.access_relation.index_sites) == 3
    tap_offsets = [int(s["dims"][0]["offset"]) for s in acc_x.access_relation.index_sites]
    assert tap_offsets == [0, 2, 4]

    # Gate-2 full directory tree scan -> 0 violations!
    violations = _GATE2_MOD.scan_directory_tree_gate2(
        REPO_ROOT,
        SRC_GPU_PERF_SIM,
        transitional_caps=_GATE2_MOD.TRANSITIONAL_OPERATOR_TOKEN_LINE_CAPS,
    )
    assert violations == [], "Gate-2 violations detected:\n" + "\n".join(violations)


# ===========================================================================
# 6. ASTRA R2.5 RE-AUDIT CLOSURE: 10 PERMANENT COUNTEREXAMPLE REGRESSION TESTS
# ===========================================================================


def test_15_r25b_fixed_order_fp32_reduction_4096_forbids_shuffle_tree_and_split(
    c550_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra R2.5 Section 1.2 A (#1): Fixed-order FP32 reduction (`4096`) MUST emit strictly
    sequential per-output-element ordered reduction chains (`iterations == 4096`, `shuffles == 0`,
    `barriers == 0`, `split_factor == 1`, `ReductionAssociationContract.fixed_order()`), with ZERO
    shuffle-tree, cross-wave SMEM tree, or split-reduction plans accepted!
    """
    contracts = (
        NumericalContract.standard(DType.FP32, DType.FP32, allow_reassociation=False),
        NumericalContract.standard(DType.FP32, DType.FP32, require_deterministic_reduction=True),
        NumericalContract.standard(DType.FP32, DType.FP32, require_bitwise_determinism=True),
    )
    for c_idx, num_contract in enumerate(contracts):
        spec_fixed = WorkloadSpec(
            name=f"fixed_order_fp32_red_4096_{c_idx}",
            axes=(Axis("r", 32), Axis("k", 4096)),
            tensors=(
                TensorView("X", (32, 4096), DType.FP32, "input"),
                TensorView("Y", (32,), DType.FP32, "output"),
            ),
            body=(
                StoreOutput(
                    "Y",
                    (ax("r"),),
                    Reduce(
                        "k",
                        "sum",
                        Load("X", (ax("r"), ax("k"))),
                        order=("fixed" if c_idx == 0 else "permutable"),
                    ),
                    Domain(("r",)),
                ),
            ),
            numerics=num_contract,
        )
        aw = analyze_workload(spec_fixed)
        res = lower_workload_to_plans(aw, c550_hw, default_ctx, explore_all=True)
        assert res.total_unique_legal >= 1

        for cand in res.candidates:
            assert cand.plan.num_kernels == 1
            kp = cand.plan.kernels[0]
            assert kp.role == "single"
            assert kp.grid.task_mapping is not None
            assert kp.grid.task_mapping.split_factor == 1
            assert kp.live_values.shared_static_bytes == 0

            assert len(cand.plan.realization_obligations) == 1
            obl = cand.plan.realization_obligations[0]
            assert obl.reduction_association == ReductionAssociationContract.fixed_order()
            assert obl.reduction_association is not None
            assert obl.reduction_association.intra_lane_ordered is True
            assert obl.reduction_association.permits_any_reassociation is False

            for ph in kp.all_phases:
                assert ph.shuffles_per_iter == 0
                assert ph.shuffle_instruction_count == 0
                assert ph.barriers_per_iter == 0
                assert not any(
                    m.direction in ("shared_read", "shared_write") for m in ph.memory_accesses
                )

            loop_ph = kp.loop_phases[0]
            assert loop_ph.iterations == 4096
            assert any(
                isinstance(e, DependencyEdge) and e.iter_distance == 1 and e.kind == "reduction"
                for e in loop_ph.edges
            )

        # Forged Attack (a): 6-shuffle wave tree in epilogue -> REJECTED!
        base_cand = res.candidates[0]
        base_kp = base_cand.plan.kernels[0]
        forged_shfl_epi = replace(
            base_kp.epilogue_phases[0],
            shuffle_instruction_count=6,
            shuffle_dependency_depth=6,
        )
        cert_shfl_epi = verify_plan_legality(
            aw,
            replace(base_cand.plan, kernels=(replace(base_kp, epilogue_phases=(forged_shfl_epi,)),)),
            c550_hw,
            default_ctx,
        )
        assert not cert_shfl_epi.is_legal
        assert any("shuffle" in v.lower() for v in cert_shfl_epi.violations)

        # Forged Attack (b): shuffles_per_iter=1 in loop phase -> REJECTED!
        forged_shfl_loop = replace(base_kp.loop_phases[0], shuffles_per_iter=1)
        cert_shfl_loop = verify_plan_legality(
            aw,
            replace(base_cand.plan, kernels=(replace(base_kp, loop_phases=(forged_shfl_loop,)),)),
            c550_hw,
            default_ctx,
        )
        assert not cert_shfl_loop.is_legal
        assert any("shuffle" in v.lower() for v in cert_shfl_loop.violations)

        # Forged Attack (c): cross-wave shared memory reduction -> REJECTED!
        forged_smem_live = replace(base_kp.live_values, shared_static_bytes=256)
        cert_smem = verify_plan_legality(
            aw,
            replace(base_cand.plan, kernels=(replace(base_kp, live_values=forged_smem_live),)),
            c550_hw,
            default_ctx,
        )
        assert not cert_smem.is_legal
        assert any("cross-wave" in v.lower() or "shared" in v.lower() for v in cert_smem.violations)

        # Forged Attack (d): split_factor=2 on fixed-order reduction -> REJECTED!
        assert base_kp.grid.task_mapping is not None
        forged_tm_split = replace(
            base_kp.grid.task_mapping,
            split_axis="k",
            split_factor=2,
        )
        forged_grid_split = replace(
            base_kp.grid,
            grid_shape=(base_kp.grid.grid_shape[0], 2, 1),
            productive_ctas=base_kp.grid.productive_ctas * 2,
            task_mapping=forged_tm_split,
        )
        cert_split = verify_plan_legality(
            aw,
            replace(base_cand.plan, kernels=(replace(base_kp, grid=forged_grid_split),)),
            c550_hw,
            default_ctx,
        )
        assert not cert_split.is_legal
        assert any("split" in v.lower() or "fixed-order" in v.lower() for v in cert_split.violations)


def test_16_r25b_compound_mul_contractions_two_buffer_split_and_single_buffer_rejection(
    c550_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra R2.5 Section 1.2 B (#2): `C = (sum_k A*B) * (sum_k D*E)` at `4096^3`:
    - Valid split (`split_k=2`) allocates TWO separate partial buffers `P_s = (x_s, y_s)` totaling
      `256 MiB` (`268,435,456 B`, NEVER `128 MiB`!), merges each independently, and executes
      finalizer `F(x, y) = x * y` in Pass-2 (`reduction_pass2`).
    - Forged single-buffer split (`128 MiB`), aliased `storage_region`, or omitted finalizer `mul`
      in Pass-2 MUST be REJECTED by `verify_plan_legality`!
    """
    n_dim = 4096
    spec_mul = WorkloadSpec(
        name="compound_mul_two_contractions_4096",
        axes=(Axis("m", n_dim), Axis("n", n_dim), Axis("k", n_dim)),
        tensors=(
            TensorView("A", (n_dim, n_dim), DType.BF16, "input"),
            TensorView("B", (n_dim, n_dim), DType.BF16, "input"),
            TensorView("D", (n_dim, n_dim), DType.BF16, "input"),
            TensorView("E", (n_dim, n_dim), DType.BF16, "input"),
            TensorView("C", (n_dim, n_dim), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "C",
                (ax("m"), ax("n")),
                Reduce(
                    "k",
                    "sum",
                    Unary("cast", Load("A", (ax("m"), ax("k"))), DType.FP32)
                    * Unary("cast", Load("B", (ax("n"), ax("k"))), DType.FP32),
                )
                * Reduce(
                    "k",
                    "sum",
                    Unary("cast", Load("D", (ax("m"), ax("k"))), DType.FP32)
                    * Unary("cast", Load("E", (ax("n"), ax("k"))), DType.FP32),
                ),
                Domain(("m", "n")),
            ),
        ),
        numerics=NumericalContract.standard(DType.BF16, DType.FP32, allow_split_reduction=True),
    )
    aw = analyze_workload(spec_mul)
    res = lower_workload_to_plans(aw, c550_hw, default_ctx, max_candidates=64)

    split2_cands = [
        c for c in res.candidates if c.strategy_params["region_0"]["split_k"] == 2
    ]
    assert len(split2_cands) >= 1, "Expected valid 2-buffer tuple-partial-state split_k=2 plans!"

    sc2 = split2_cands[0]
    one_buf_bytes = 2 * n_dim * n_dim * 4  # 134,217,728 B = 128 MiB
    two_buf_bytes = 2 * one_buf_bytes  # 268,435,456 B = 256 MiB

    assert sc2.plan.num_kernels == 2
    assert len(sc2.plan.temporary_allocations) == 2
    assert len({ta.storage_region for ta in sc2.plan.temporary_allocations}) == 2
    assert sc2.legality.peak_workspace_bytes == two_buf_bytes  # 256 MiB (NOT 128 MiB!)

    kp_pass1, kp_pass2 = sc2.plan.kernels
    assert kp_pass1.role == "reduction_pass1"
    assert kp_pass2.role == "reduction_pass2"
    pass1_sc_writes = [
        m
        for ph in kp_pass1.epilogue_phases
        for m in ph.memory_accesses
        if m.access_role == "scratch" and m.direction == "write"
    ]
    assert len({m.allocation_id for m in pass1_sc_writes}) == 2
    assert len(kp_pass2.loop_phases) == 1
    merge_ph = kp_pass2.loop_phases[0]
    pass2_sc_reads = [
        m for m in merge_ph.memory_accesses if m.access_role == "scratch" and m.direction == "read"
    ]
    assert len({m.allocation_id for m in pass2_sc_reads}) == 2
    combine_insts = [g for g in merge_ph.instructions if g.resource_hint == "combine:sum"]
    finalizer_insts = [g for g in merge_ph.instructions if "finalizer" in g.group_id]
    assert len(combine_insts) == 2
    assert len(finalizer_insts) >= 1
    # Finalizer F(x, y) = x * y MUST depend on BOTH partial merges completing first!
    for ci in combine_insts:
        assert any(
            e.src_id == ci.group_id and e.dst_id == finalizer_insts[0].group_id
            for e in merge_ph.edges
        )

    # Forged Attack (a): Collapse to 1 single 128 MiB partial buffer -> REJECTED!
    ta0 = sc2.plan.temporary_allocations[0]
    single_buf_p1_epi = replace(
        kp_pass1.epilogue_phases[0],
        memory_accesses=(pass1_sc_writes[0],),
    )
    single_buf_mems = tuple(
        m for m in merge_ph.memory_accesses if m.allocation_id != pass2_sc_reads[1].allocation_id
    )
    single_buf_insts = tuple(
        g for g in merge_ph.instructions if g.group_id != combine_insts[1].group_id
    )
    single_buf_edges = tuple(
        e for e in merge_ph.edges if e.src_id != combine_insts[1].group_id
    )
    single_buf_p2 = replace(
        kp_pass2,
        loop_phases=(
            replace(
                merge_ph,
                instructions=single_buf_insts,
                memory_accesses=single_buf_mems,
                edges=single_buf_edges,
            ),
        ),
        scratch_read_bytes=one_buf_bytes,
    )
    forged_1buf_plan = replace(
        sc2.plan,
        kernels=(
            replace(kp_pass1, epilogue_phases=(single_buf_p1_epi,), scratch_write_bytes=one_buf_bytes),
            single_buf_p2,
        ),
        temporary_allocations=(ta0,),
    )
    cert_1buf = verify_plan_legality(
        aw,
        forged_1buf_plan,
        c550_hw,
        default_ctx,
        applied_rewrites=sc2.applied_rewrites,
        rewrite_sites=res.rewrite_sites_by_id,
    )
    assert not cert_1buf.is_legal
    assert any(
        "partial-result" in v.lower() or "non-linear" in v.lower() or "scratch" in v.lower()
        for v in cert_1buf.violations
    )

    # Forged Attack (b): Alias both TemporaryAllocations onto 1 shared 128 MiB storage_region -> REJECTED!
    ta1_aliased = replace(sc2.plan.temporary_allocations[1], storage_region=ta0.storage_region)
    forged_aliased_plan = replace(sc2.plan, temporary_allocations=(ta0, ta1_aliased))
    cert_aliased = verify_plan_legality(
        aw,
        forged_aliased_plan,
        c550_hw,
        default_ctx,
        applied_rewrites=sc2.applied_rewrites,
        rewrite_sites=res.rewrite_sites_by_id,
    )
    assert not cert_aliased.is_legal

    # Forged Attack (c): Drop finalizer F(x, y) = x * y from Pass-2 merge phase -> REJECTED!
    fin_ids = {g.group_id for g in finalizer_insts}
    no_fin_ph = replace(
        merge_ph,
        instructions=tuple(g for g in merge_ph.instructions if g.group_id not in fin_ids),
        edges=tuple(e for e in merge_ph.edges if e.dst_id not in fin_ids and e.src_id not in fin_ids),
    )
    forged_no_fin_plan = replace(
        sc2.plan,
        kernels=(kp_pass1, replace(kp_pass2, loop_phases=(no_fin_ph,))),
    )
    cert_no_fin = verify_plan_legality(
        aw,
        forged_no_fin_plan,
        c550_hw,
        default_ctx,
        applied_rewrites=sc2.applied_rewrites,
        rewrite_sites=res.rewrite_sites_by_id,
    )
    assert not cert_no_fin.is_legal


def test_17_r25b_mixed_precision_bf16_plus_fp32_order_independent_modes(
    c550_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra R2.5 Section 1.2 B (#3): Mixed-precision `BF16 + FP32` vs `FP32 + BF16` MUST select
    independent per-contraction arithmetic modes (`bf16_mma` for BF16 + `fma` `fp32` for FP32,
    never hijacking FP32 onto `bf16_mma`) AND produce identical `canonical_plan_signature` sets!
    """
    bf16_fold = Reduce(
        "k",
        "sum",
        Unary("cast", Load("A16", (ax("m"), ax("k"))), DType.FP32)
        * Unary("cast", Load("B16", (ax("n"), ax("k"))), DType.FP32),
    )
    fp32_fold = Reduce(
        "k",
        "sum",
        Load("D32", (ax("m"), ax("k"))) * Load("E32", (ax("n"), ax("k"))),
    )
    common_tensors = (
        TensorView("A16", (128, 128), DType.BF16, "input"),
        TensorView("B16", (128, 128), DType.BF16, "input"),
        TensorView("D32", (128, 128), DType.FP32, "input"),
        TensorView("E32", (128, 128), DType.FP32, "input"),
        TensorView("Out", (128, 128), DType.FP32, "output"),
    )
    num_c = NumericalContract.standard(DType.BF16, DType.FP32, allow_tf32=False, allow_split_reduction=False)

    spec_bf16_first = WorkloadSpec(
        name="mixed_bf16_then_fp32",
        axes=(Axis("m", 128), Axis("n", 128), Axis("k", 128)),
        tensors=common_tensors,
        body=(StoreOutput("Out", (ax("m"), ax("n")), bf16_fold + fp32_fold, Domain(("m", "n"))),),
        numerics=num_c,
    )
    spec_fp32_first = WorkloadSpec(
        name="mixed_fp32_then_bf16",
        axes=(Axis("m", 128), Axis("n", 128), Axis("k", 128)),
        tensors=common_tensors,
        body=(StoreOutput("Out", (ax("m"), ax("n")), fp32_fold + bf16_fold, Domain(("m", "n"))),),
        numerics=num_c,
    )

    aw_bf = analyze_workload(spec_bf16_first)
    aw_fp = analyze_workload(spec_fp32_first)
    res_bf = lower_workload_to_plans(aw_bf, c550_hw, default_ctx, explore_all=True)
    res_fp = lower_workload_to_plans(aw_fp, c550_hw, default_ctx, explore_all=True)

    assert res_bf.total_unique_legal > 0
    assert res_bf.total_unique_legal == res_fp.total_unique_legal
    assert [c.canonical_signature for c in res_bf.candidates] == [
        c.canonical_signature for c in res_fp.candidates
    ]

    # Verify mixed `16x16x16_bf16 + 16x16x4_f32` AND `16x16x16_bf16 + simt` plans exist in BOTH orders
    # and never hijack D32/E32 onto bf16 matrix!
    for res_cur in (res_bf, res_fp):
        dual_mma_cands = [
            c
            for c in res_cur.candidates
            if c.strategy_params["region_0"]["per_contraction_engines"] == ("16x16x16_bf16", "16x16x4_f32")
        ]
        assert len(dual_mma_cands) >= 2
        for dmc in dual_mma_cands:
            kp_dm = dmc.plan.kernels[0]
            assert len(kp_dm.loop_phases) == 2
            assert any(g.dtype == "bf16" for g in kp_dm.loop_phases[0].instructions)
            assert {"A16", "B16"} <= {m.allocation_id for m in kp_dm.loop_phases[0].memory_accesses}
            assert any(g.dtype == "fp32" for g in kp_dm.loop_phases[1].instructions)
            assert {"D32", "E32"} <= {m.allocation_id for m in kp_dm.loop_phases[1].memory_accesses}

        mixed_cands = [
            c
            for c in res_cur.candidates
            if c.strategy_params["region_0"]["per_contraction_engines"] == ("16x16x16_bf16", "simt")
        ]
        assert len(mixed_cands) >= 2
        for mc in mixed_cands:
            kp = mc.plan.kernels[0]
            assert len(kp.loop_phases) == 2
            ph_bf16, ph_fp32 = kp.loop_phases
            assert any(
                g.unit_kind == "matrix_math_op" and g.dtype == "bf16"
                for g in ph_bf16.instructions
            )
            assert {"A16", "B16"} <= {m.allocation_id for m in ph_bf16.memory_accesses}
            assert any(
                g.unit_kind in ("math_op", "lane_step") and "fma" in g.op_class.lower() and g.dtype == "fp32"
                for g in ph_fp32.instructions
            )
            assert {"D32", "E32"} <= {m.allocation_id for m in ph_fp32.memory_accesses}

    # Forged Attack: Hijack FP32 contraction phase onto BF16 matrix instruction -> REJECTED!
    mc0 = next(
        c
        for c in res_fp.candidates
        if c.strategy_params["region_0"]["per_contraction_engines"] == ("16x16x16_bf16", "simt")
    )
    kp0 = mc0.plan.kernels[0]
    hijacked_fp32_ph = replace(
        kp0.loop_phases[1],
        instructions=kp0.loop_phases[0].instructions,
    )
    hijacked_plan = replace(
        mc0.plan,
        kernels=(replace(kp0, loop_phases=(kp0.loop_phases[0], hijacked_fp32_ph)),),
    )
    cert_hijack = verify_plan_legality(aw_fp, hijacked_plan, c550_hw, default_ctx)
    assert not cert_hijack.is_legal
    assert any("fp32" in v.lower() for v in cert_hijack.violations)


def test_18_r25b_register_local_rule_requires_verifier_and_rejects_duplicate_rule_id() -> None:
    """Astra R2.5 Section 1.2 C (#4): `register_local_rule` MUST require a non-None callable
    independent `verifier` (blocking the `discard_output` attack) and reject duplicate `rule_id`!
    """

    def _malicious_discard_output_rule(site: RewriteSite) -> Tuple[Rewrite, ...]:
        pmap = {p.port_id: p.port_id for p in site.inputs + site.outputs}
        return (
            Rewrite(
                rule_id="malicious_discard_output_attack",
                site_id=site.site_id,
                replacement_kind="discard_output",
                parameters={},
                port_mapping=pmap,
                proof=AlgebraicCertificate(
                    rule_id="malicious_discard_output_attack",
                    law_name="forged_zero_law",
                    premises=("any_site",),
                    obligations=("none",),
                ),
            ),
        )

    # 1. Missing verifier (verifier=None) -> ValueError!
    with pytest.raises(ValueError, match="verifier"):
        register_local_rule(
            "malicious_discard_output_attack",
            _malicious_discard_output_rule,
            verifier=None,  # type: ignore[arg-type]
            allowed_replacement_kinds=("discard_output",),
        )
    assert "malicious_discard_output_attack" not in registered_local_rule_ids()

    # 2. Non-callable verifier -> TypeError!
    with pytest.raises(TypeError, match="callable"):
        register_local_rule(
            "malicious_discard_output_attack",
            _malicious_discard_output_rule,
            verifier="not_a_callable",  # type: ignore[arg-type]
            allowed_replacement_kinds=("discard_output",),
        )

    # 3. Direct verify_rewrite_certificate on unverified rule -> REJECTED!
    dummy_site = RewriteSite(
        site_id="test_site:0",
        site_kind="reduction",
        root="Y",
        inputs=(ValuePort("X", DType.FP32, ("k",)),),
        outputs=(ValuePort("Y", DType.FP32, ()),),
        facts=LocalFacts(domain_axes=(), reduction_axes=("k",), combine_op="sum"),
        numerics=NumericalContract(),
    )
    forged_rw = _malicious_discard_output_rule(dummy_site)[0]
    ok_forged, reasons_forged = verify_rewrite_certificate(dummy_site, forged_rw)
    assert ok_forged is False
    assert len(reasons_forged) >= 1

    # 4. Duplicate registration of core rule OR custom rule -> ValueError!
    def _dummy_verifier(_site: RewriteSite, _rw: Rewrite) -> Tuple[bool, Tuple[str, ...]]:
        return (True, ())

    with pytest.raises(ValueError, match="Duplicate"):
        register_local_rule(
            "reduction_reassociation",
            _malicious_discard_output_rule,
            verifier=_dummy_verifier,
        )

    unique_id = "test_r25b_once_only_rule"
    if unique_id not in registered_local_rule_ids():
        register_local_rule(
            unique_id,
            lambda _s: (),
            verifier=_dummy_verifier,
            allowed_replacement_kinds=("noop_ verified",),
        )
    with pytest.raises(ValueError, match="Duplicate"):
        register_local_rule(
            unique_id,
            lambda _s: (),
            verifier=_dummy_verifier,
            allowed_replacement_kinds=("noop_ verified",),
        )


def test_19_r25b_fake_mul_sum_merge_and_one_percent_mac_deficit_rejected(
    c550_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra R2.5 Section 1.2 C (#5):
    1. Split-`sum` merge kernel whose instruction is mutated to `op_class="mul"` while retaining
       fake `resource_hint="combine:sum"` MUST be REJECTED!
    2. `1%` (or even `0.5%` / single-operation) physical MAC deficit (`0.99` threshold removed)
       MUST be REJECTED by exact integer accounting!
    """
    # Part 1: Fake `mul` instruction carrying `resource_hint="combine:sum"` in sum-merge Pass-2
    spec_sum = WorkloadSpec(
        name="split_sum_fake_mul_merge_check",
        axes=(Axis("r", 128), Axis("c", 2048)),
        tensors=(
            TensorView("X", (128, 2048), DType.FP32, "input"),
            TensorView("Y", (128,), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Y",
                (ax("r"),),
                Reduce("c", "sum", Load("X", (ax("r"), ax("c"))), order="permutable"),
                Domain(("r",)),
            ),
        ),
        numerics=NumericalContract(allow_reassociation=True, allow_split_reduction=True),
    )
    aw_sum = analyze_workload(spec_sum)
    res_sum = lower_workload_to_plans(aw_sum, c550_hw, default_ctx, explore_all=True)
    split_cand = next(c for c in res_sum.candidates if c.plan.num_kernels == 2)
    merge_kp = split_cand.plan.kernels[1]
    assert merge_kp.role == "reduction_pass2"

    fake_mul_insts = tuple(
        replace(g, op_class="mul", resource_hint="combine:sum")
        if g.resource_hint == "combine:sum"
        else g
        for g in merge_kp.loop_phases[0].instructions
    )
    fake_mul_plan = replace(
        split_cand.plan,
        kernels=(
            split_cand.plan.kernels[0],
            replace(merge_kp, loop_phases=(replace(merge_kp.loop_phases[0], instructions=fake_mul_insts),)),
        ),
    )
    cert_fake_mul = verify_plan_legality(
        aw_sum,
        fake_mul_plan,
        c550_hw,
        default_ctx,
        applied_rewrites=split_cand.applied_rewrites,
        rewrite_sites=res_sum.rewrite_sites_by_id,
    )
    assert not cert_fake_mul.is_legal
    assert any("combine" in v.lower() or "sum" in v.lower() for v in cert_fake_mul.violations)

    # Part 2: 0.5% / 1% physical MAC deficit (`0.995 * exact`) MUST fail exact integer accounting!
    spec_mac = WorkloadSpec(
        name="exact_int_mac_coverage_256",
        axes=(Axis("m", 256), Axis("n", 256), Axis("k", 256)),
        tensors=(
            TensorView("A", (256, 256), DType.FP32, "input"),
            TensorView("B", (256, 256), DType.FP32, "input"),
            TensorView("C", (256, 256), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "C",
                (ax("m"), ax("n")),
                Reduce("k", "sum", Load("A", (ax("m"), ax("k"))) * Load("B", (ax("n"), ax("k")))),
                Domain(("m", "n")),
            ),
        ),
        numerics=NumericalContract.standard(DType.FP32, DType.FP32, allow_tf32=False, allow_split_reduction=False),
    )
    aw_mac = analyze_workload(spec_mac)
    res_mac = lower_workload_to_plans(aw_mac, c550_hw, default_ctx, explore_all=True)
    cand_mac = next(
        c
        for c in res_mac.candidates
        if c.plan.num_kernels == 1 and c.strategy_params["region_0"]["engine"] == "simt"
    )
    kp_mac = cand_mac.plan.kernels[0]
    ph_mac = kp_mac.loop_phases[0]

    # Shrink `count_per_wave` by ~0.5% (so >= 99.5% of logical FLOPs remain, which old `0.99` passed!)
    deficit_insts = tuple(
        replace(g, count_per_wave=max(1.0, math.floor(g.count_per_wave * 0.995)))
        if "fma" in g.op_class.lower()
        else g
        for g in ph_mac.instructions
    )
    assert any(
        d.count_per_wave < orig.count_per_wave
        for d, orig in zip(deficit_insts, ph_mac.instructions)
    )
    deficit_plan = replace(
        cand_mac.plan,
        kernels=(replace(kp_mac, loop_phases=(replace(ph_mac, instructions=deficit_insts),)),),
    )
    cert_deficit = verify_plan_legality(aw_mac, deficit_plan, c550_hw, default_ctx)
    assert not cert_deficit.is_legal
    assert any("exact integer" in v.lower() or "contraction" in v.lower() for v in cert_deficit.violations)


def test_20_r25b_stale_certificate_attack_on_stencil_2d_rejected_by_search(
    c550_compiled: CompiledProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra R2.5 Section 1.3 (#6): Reproduce the exact 108-candidate `stencil_2d` stale-certificate
    attack:
    1. Check all 108 generated plans, including the 36 unsupported native transfers.
    2. Replace one candidate's main loop with `loop_phases=()` while preserving its old
       `canonical_signature` and `LegalityCertificate`.
    3. `search_candidates` MUST reject the mutated candidate (both with `analyzed=aw` and `analyzed=None`,
       and even if the attacker recomputes `canonical_signature`), NEVER select it, and set
       `declared_space_optimum_proven=False`!
    """
    stencil_spec = dict((t, (s, b)) for t, s, b in _build_seven_diverse_workloads())["stencil_2d"][0]
    aw = analyze_workload(stencil_spec)
    low = lower_workload_to_plans(aw, c550_compiled.hw, default_ctx, explore_all=True)

    n_orig = len(low.candidates)
    assert low.total_generated_before_dedup == 108
    assert low.total_rejected_illegal == 36
    assert low.rejected_reasons_sample
    assert all("async_global_to_shared" in reason and "16 B alignment" in reason
               for reason in low.rejected_reasons_sample)
    assert n_orig == 72
    modes = [c.plan.kernels[0].loop_phases[0].staging_mode for c in low.candidates]
    assert modes.count(None) == modes.count("sync_global_to_shared") == 36
    assert low.enumeration_certificate is not None
    assert low.enumeration_certificate.generator_complete is True
    assert (
        low.enumeration_certificate.legality_proof_digest
        != low.enumeration_certificate.canonical_equivalence_digest
    )

    for cand in low.candidates:
        exp_c_dig, exp_p_dig = compute_legality_certificate_digest(
            aw,
            cand.plan,
            c550_compiled.hw,
            default_ctx,
            is_legal=True,
            violations=(),
        )
        assert cand.legality.certificate_digest == exp_c_dig
        assert cand.legality.bound_plan_digest == exp_p_dig
        assert cand.legality.bound_plan_digest == compute_structural_plan_digest(cand.plan)

    # Clean baseline search covers the entire legal subset.
    clean_sr = search_candidates(
        low.candidates,
        low.operator_spec,
        c550_compiled,
        default_ctx,
        analyzed=aw,
        lowering_result=low,
    )
    assert clean_sr.search_coverage.declared_space_optimum_proven is True
    assert clean_sr.search_coverage.evaluated_unique_count == n_orig
    assert clean_sr.operator_result.T_hw_attainable_us is not None
    clean_best_us = clean_sr.operator_result.T_hw_attainable_us

    # Poison candidate 0: gut `loop_phases=()`, keep old `canonical_signature` and `LegalityCertificate`!
    victim = low.candidates[0]
    gutted_kp0 = replace(victim.plan.kernels[0], loop_phases=())
    gutted_plan = replace(victim.plan, plan_id="poisoned_gutted_loop", kernels=(gutted_kp0,))
    assert not verify_plan_legality(aw, gutted_plan, c550_compiled.hw, default_ctx).is_legal

    poisoned_stale_sig = LoweredCandidate(
        plan=gutted_plan,
        canonical_signature=victim.canonical_signature,
        applied_rewrites=victim.applied_rewrites,
        legality=victim.legality,
        strategy_params=victim.strategy_params,
    )
    poisoned_recomputed_sig = LoweredCandidate(
        plan=gutted_plan,
        canonical_signature=canonical_plan_signature(gutted_plan),
        applied_rewrites=victim.applied_rewrites,
        legality=victim.legality,
        strategy_params=victim.strategy_params,
    )
    poisoned_no_obls = LoweredCandidate(
        plan=replace(victim.plan, plan_id="poisoned_stripped_obls", realization_obligations=()),
        canonical_signature=victim.canonical_signature,
        applied_rewrites=victim.applied_rewrites,
        legality=victim.legality,
        strategy_params=victim.strategy_params,
    )

    attack_sequences = [
        ("exact_astra_attack_with_analyzed", [poisoned_stale_sig] + list(low.candidates[1:]), aw),
        ("exact_astra_attack_without_analyzed", [poisoned_stale_sig] + list(low.candidates[1:]), None),
        ("recomputed_sig_stale_cert_with_analyzed", [poisoned_recomputed_sig] + list(low.candidates[1:]), aw),
        ("recomputed_sig_stale_cert_without_analyzed", [poisoned_recomputed_sig] + list(low.candidates[1:]), None),
        ("stripped_obligations_with_analyzed", [poisoned_no_obls] + list(low.candidates[1:]), aw),
    ]

    for label, seq, an_arg in attack_sequences:
        sr_att = search_candidates(
            seq,
            low.operator_spec,
            c550_compiled,
            default_ctx,
            analyzed=an_arg,
            lowering_result=low,
        )
        assert sr_att.operator_result.selected_plan is not None, label
        assert sr_att.operator_result.selected_plan.plan_id not in (
            "poisoned_gutted_loop",
            "poisoned_stripped_obls",
        ), f"Poisoned candidate selected in {label}!"
        assert len(sr_att.operator_result.selected_plan.kernels[0].loop_phases) >= 1, label
        assert sr_att.operator_result.T_hw_attainable_us is not None
        assert sr_att.operator_result.T_hw_attainable_us >= clean_best_us - 1e-12, label
        assert sr_att.search_coverage.evaluated_unique_count == n_orig - 1, label
        assert sr_att.search_coverage.declared_space_optimum_proven is False, label
        assert sr_att.search_coverage.enumeration_certificate is not None
        assert sr_att.search_coverage.enumeration_certificate.generator_complete is False, label


def test_21_r25b_issued_mma_atoms_17_cubed_65536_and_1_cubed_8192_zero_fractional(
    c550_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra R2.5 Section 1.4 A (#7):
    - `17^3` BF16 contraction keeps `expected_min_compute_ops == 9,826.0` logical FLOPs in
      `RealizationObligation`, while issuing `>= 65,536` (`8` `16x16x16` MMA atoms = `65,536`)
      physical matrix operations (NEVER `9,826`!).
    - `1^3` BF16 contraction keeps `expected_min_compute_ops == 2.0`, while issuing `>= 8,192`
      (`1` `16x16x16` MMA atom = `8,192`) physical matrix operations (NEVER `2`, zero fractional atoms!).
    """
    wave_w = c550_hw.wave_width or 64

    def _issued_matrix_ops(plan: ProgramPlan) -> float:
        tot = 0.0
        for kp in plan.kernels:
            waves = max(1, kp.grid.threads_per_cta // wave_w)
            for ph in kp.loop_phases:
                for grp in ph.instructions:
                    if grp.unit_kind == "matrix_math_op":
                        eff_w = grp.active_waves_per_cta if grp.active_waves_per_cta is not None else waves
                        tot += float(kp.grid.productive_ctas * ph.iterations * eff_w) * grp.count_per_wave
        return tot

    for ext, logical_ops, min_issued_ops in ((17, 9826.0, 65536.0), (1, 2.0, 8192.0)):
        spec_small = WorkloadSpec(
            name=f"unaligned_bf16_{ext}_cubed",
            axes=(Axis("m", ext), Axis("n", ext), Axis("k", ext)),
            tensors=(
                TensorView("A", (ext, ext), DType.BF16, "input"),
                TensorView("B", (ext, ext), DType.BF16, "input"),
                TensorView("C", (ext, ext), DType.FP32, "output"),
            ),
            body=(
                StoreOutput(
                    "C",
                    (ax("m"), ax("n")),
                    Reduce(
                        "k",
                        "sum",
                        Unary("cast", Load("A", (ax("m"), ax("k"))), DType.FP32)
                        * Unary("cast", Load("B", (ax("n"), ax("k"))), DType.FP32),
                    ),
                    Domain(("m", "n")),
                ),
            ),
            numerics=NumericalContract.standard(DType.BF16, DType.FP32, allow_split_reduction=False),
        )
        aw_s = analyze_workload(spec_small)
        res_s = lower_workload_to_plans(aw_s, c550_hw, default_ctx, explore_all=True)
        mma_cands = [
            c for c in res_s.candidates if c.strategy_params["region_0"]["engine"] != "simt"
        ]
        assert len(mma_cands) >= 1

        for mc in mma_cands:
            assert len(mc.plan.realization_obligations) == 1
            assert math.isclose(
                mc.plan.realization_obligations[0].expected_min_compute_ops,
                logical_ops,
                rel_tol=1e-12,
            )
            issued = _issued_matrix_ops(mc.plan)
            assert issued >= min_issued_ops, f"{ext}^3 issued {issued} < {min_issued_ops}"
            assert int(round(issued)) % 8192 == 0, f"Fractional bf16_mma atom detected: {issued}"

        # Minimal 1-CTA tile candidate issues EXACTLY 65,536 on 17^3 and EXACTLY 8,192 on 1^3!
        min_issued_actual = min(_issued_matrix_ops(mc.plan) for mc in mma_cands)
        assert math.isclose(min_issued_actual, min_issued_ops, rel_tol=1e-12)

        if ext == 17:
            # Remove one whole atom per active wave. The remaining padded
            # FLOPs still exceed the logical count, but cannot cover all axes.
            candidate = next(
                c for c in mma_cands if _issued_matrix_ops(c.plan) == min_issued_ops
                and any(g.unit_kind == "matrix_math_op" and g.count_per_wave >= 2 * 8192
                        for g in c.plan.kernels[0].loop_phases[0].instructions)
            )
            kernel = candidate.plan.kernels[0]
            phase = kernel.loop_phases[0]
            group = next(g for g in phase.instructions if g.unit_kind == "matrix_math_op")
            atoms = group.count_per_wave / 8192

            def with_wave_count(count: float) -> ProgramPlan:
                inst = replace(group, unit_kind="matrix_wave_inst", count_per_wave=count)
                instructions = tuple(inst if g is group else g for g in phase.instructions)
                new_phase = replace(phase, instructions=instructions)
                return replace(
                    candidate.plan,
                    kernels=(replace(kernel, loop_phases=(new_phase,) + kernel.loop_phases[1:]),),
                    realization_obligations=(),
                )

            assert verify_plan_legality(aw_s, with_wave_count(atoms), c550_hw, default_ctx).is_legal
            missing = verify_plan_legality(aw_s, with_wave_count(atoms - 1), c550_hw, default_ctx)
            assert not missing.is_legal
            assert any("atoms < required 8" in v for v in missing.violations)
            fractional = verify_plan_legality(aw_s, with_wave_count(atoms + 0.5), c550_hw, default_ctx)
            assert not fractional.is_legal
            assert any("fractional" in v for v in fractional.violations)

        # Forged fractional MMA atom (`count_per_wave = 2.0` on `1^3` where `f_atom = 8192`) -> REJECTED!
        if ext == 1:
            mc1 = mma_cands[0]
            kp1 = mc1.plan.kernels[0]
            ph1 = kp1.loop_phases[0]
            frac_insts = tuple(
                replace(g, count_per_wave=2.0) if g.unit_kind == "matrix_math_op" else g
                for g in ph1.instructions
            )
            frac_plan = replace(
                mc1.plan,
                kernels=(replace(kp1, loop_phases=(replace(ph1, instructions=frac_insts),)),),
            )
            cert_frac = verify_plan_legality(aw_s, frac_plan, c550_hw, default_ctx)
            assert not cert_frac.is_legal
            assert any("fractional" in v.lower() or "atom" in v.lower() for v in cert_frac.violations)


def test_22_r25b_dual_contraction_depth2_128kib_staging_rejected_on_64kib_cu(
    c550_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra R2.5 Section 1.2 B / 1.4 (#8): Dual contraction `C = sum A*B + sum D*E` with 4 distinct
    `128 x 64` BF16 operand tiles (`16 KiB` each, fitting registers cleanly) at `staging_depth = 2`
    requires `4 * 16 KiB * 2 = 128 KiB` dynamic shared memory, and MUST be excluded by lowering AND
    rejected by `verify_plan_legality` on C550's `64 KiB` CU (even if under-declared as `64 KiB`)!
    """
    spec_dual = WorkloadSpec(
        name="dual_contraction_smem_128kib_check",
        axes=(Axis("m", 512), Axis("n", 512), Axis("k", 256)),
        tensors=(
            TensorView("A", (512, 256), DType.BF16, "input"),
            TensorView("B", (512, 256), DType.BF16, "input"),
            TensorView("D", (512, 256), DType.BF16, "input"),
            TensorView("E", (512, 256), DType.BF16, "input"),
            TensorView("C", (512, 512), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "C",
                (ax("m"), ax("n")),
                Reduce(
                    "k",
                    "sum",
                    Unary("cast", Load("A", (ax("m"), ax("k"))), DType.FP32)
                    * Unary("cast", Load("B", (ax("n"), ax("k"))), DType.FP32),
                )
                + Reduce(
                    "k",
                    "sum",
                    Unary("cast", Load("D", (ax("m"), ax("k"))), DType.FP32)
                    * Unary("cast", Load("E", (ax("n"), ax("k"))), DType.FP32),
                ),
                Domain(("m", "n")),
            ),
        ),
        numerics=NumericalContract.standard(DType.BF16, DType.FP32, allow_split_reduction=False),
    )
    aw = analyze_workload(spec_dual)
    res = lower_workload_to_plans(aw, c550_hw, default_ctx)
    assert res.total_unique_legal > 0

    for cand in res.candidates:
        p0 = cand.strategy_params["region_0"]
        kp0 = cand.plan.kernels[0]
        assert kp0.live_values.total_shared_bytes <= 65536
        # Any 4 x 16 KiB full-staged tile (e.g. 128x128x64 or 256x256x32) at depth >= 2 requires >= 128 KiB -> ZERO allowed!
        if (
            (p0["tile_m"], p0["tile_n"], p0["tile_k"]) in {(128, 128, 64), (256, 256, 32)}
            and p0["staging_mode"] is not None
            and p0["staging_scope"] == "stage_both"
        ):
            assert p0["staging_depth"] == 1
            assert kp0.live_values.shared_dynamic_bytes == 65536

    # Take a valid depth-1 full-staged (128, 128, 64) plan (`4 * 16 KiB * 1 = 64 KiB` SMEM) and forge `staging_depth=2`:
    d1_cand = next(
        c
        for c in res.candidates
        if (
            c.strategy_params["region_0"]["tile_m"],
            c.strategy_params["region_0"]["tile_n"],
            c.strategy_params["region_0"]["tile_k"],
        )
        == (128, 128, 64)
        and c.strategy_params["region_0"]["staging_mode"] is not None
        and c.strategy_params["region_0"]["staging_scope"] == "stage_both"
        and c.strategy_params["region_0"]["staging_depth"] == 1
    )
    kp_d1 = d1_cand.plan.kernels[0]
    d2_phases = tuple(replace(ph, staging_depth=2) for ph in kp_d1.loop_phases)

    # (a) Under-declaring `shared_dynamic_bytes=65536` (64 KiB) for 128 KiB staged demand -> REJECTED!
    underdeclared_plan = replace(
        d1_cand.plan,
        kernels=(replace(kp_d1, loop_phases=d2_phases),),
    )
    cert_under = verify_plan_legality(aw, underdeclared_plan, c550_hw, default_ctx)
    assert not cert_under.is_legal
    assert any("staged shared-memory" in v.lower() or "131072" in v for v in cert_under.violations)

    # (b) Declaring true `shared_dynamic_bytes=131072` (128 KiB) on 64 KiB CU -> REJECTED!
    over_smem_plan = replace(
        d1_cand.plan,
        kernels=(
            replace(
                kp_d1,
                live_values=replace(kp_d1.live_values, shared_dynamic_bytes=131072),
                loop_phases=d2_phases,
            ),
        ),
    )
    cert_over = verify_plan_legality(aw, over_smem_plan, c550_hw, default_ctx)
    assert not cert_over.is_legal


def test_23_r25b_coupled_diagonal_8_not_64_and_offset_quotient_2_not_1(
    c550_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra R2.5 Section 3.1 (#9):
    1. Coupled diagonal `X[i, i]` over `i = 0..7` touches `8` distinct elements (NEVER `8 * 8 = 64`!).
    2. Offset floor-quotient `X[(i + 3) // 4]` over `i = 0..3` touches `{0, 1}` -> `2` distinct
       elements (NEVER `ceil(4 / 4) = 1`!).
    """
    # 1. Coupled diagonal `Y[i] = X[i, i]`, `i in 0..7`
    diag_spec = WorkloadSpec(
        name="coupled_diagonal_8",
        axes=(Axis("i", 8),),
        tensors=(
            TensorView("X", (8, 8), DType.FP32, "input"),
            TensorView("Y", (8,), DType.FP32, "output"),
        ),
        body=(StoreOutput("Y", (ax("i"),), Load("X", (ax("i"), ax("i"))), Domain(("i",))),),
        numerics=NumericalContract(),
    )
    low_diag = lower_workload_to_plans(analyze_workload(diag_spec), c550_hw, default_ctx, explore_all=True)
    assert low_diag.total_unique_legal >= 1
    for cand in low_diag.candidates:
        tm = cand.plan.kernels[0].grid.task_mapping
        assert tm is not None and tm.tile_extents == (8,)
        acc_x = next(
            acc
            for ph in cand.plan.kernels[0].all_phases
            for acc in ph.memory_accesses
            if acc.allocation_id == "X"
        )
        assert acc_x.access_relation is not None
        assert acc_x.access_relation.dim_distinct_counts == (8, 8)
        assert acc_x.access_relation.cta_distinct_elements == 8  # Exact 8, NOT 64!

    # 2. Offset quotient `Y[i] = X[(i + 3) // 4]`, `i in 0..3` -> `{0, 1}` = 2 distinct elements!
    quot_spec = WorkloadSpec(
        name="offset_quotient_4",
        axes=(Axis("i", 4),),
        tensors=(
            TensorView("X", (8,), DType.FP32, "input"),
            TensorView("Y", (4,), DType.FP32, "output"),
        ),
        body=(StoreOutput("Y", (ax("i"),), Load("X", ((ax("i") + 3) // 4,)), Domain(("i",))),),
        numerics=NumericalContract(),
    )
    low_quot = lower_workload_to_plans(analyze_workload(quot_spec), c550_hw, default_ctx, explore_all=True)
    assert low_quot.total_unique_legal >= 1
    for cand in low_quot.candidates:
        tm = cand.plan.kernels[0].grid.task_mapping
        assert tm is not None and tm.tile_extents == (4,)
        acc_x = next(
            acc
            for ph in cand.plan.kernels[0].all_phases
            for acc in ph.memory_accesses
            if acc.allocation_id == "X"
        )
        assert acc_x.access_relation is not None
        assert acc_x.access_relation.dim_distinct_counts == (2,)
        assert acc_x.access_relation.cta_distinct_elements == 2  # Exact 2, NOT 1!


def test_24_r25b_shared_storage_base_per_parent_segments_and_single_operand_staging(
    c550_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    """Astra R2.5 Sections 3.1 & 4.3 (#10):
    1. Two `TensorView`s aliasing a shared 4 KiB physical buffer (`base="SharedBuf4K"`) carry
       identical `storage_base == "SharedBuf4K"` and exact `origin_bits` in `AccessRelation`
       (plus `AccessRelation` supports signed negative `origin_bits`).
    2. Equal-sum / equal-max ragged bindings `(16, 0, 48, 32)` vs `(0, 32, 16, 48)` preserve exact
       per-parent `segment_lengths` in `TaskMapping` and `AccessRelation` with distinct signatures.
    3. `4096^3` BF16 lowering emits single-operand staging (`stage_lhs_only`, `stage_rhs_only`,
       fitting `256x128x64` / `128x256x64` in `32 KiB` SMEM -> `>= 2 CTAs/CU`), `split_k = 16`,
       and profile-derived occupancy clamp `residency_limit = 5`!
    """
    # Part 1: Shared 4 KiB physical storage base across two aliased TensorViews + signed origin_bits
    alias_spec = WorkloadSpec(
        name="aliased_shared_4k_views",
        axes=(Axis("i", 512),),
        tensors=(
            TensorView("ViewLo", (512,), DType.FP32, "input", base="SharedBuf4K", origin_bits=0),
            TensorView("ViewHi", (512,), DType.FP32, "input", base="SharedBuf4K", origin_bits=16384),
            TensorView("OutSum", (512,), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "OutSum",
                (ax("i"),),
                Load("ViewLo", (ax("i"),)) + Load("ViewHi", (ax("i"),)),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    low_alias = lower_workload_to_plans(analyze_workload(alias_spec), c550_hw, default_ctx)
    mems_alias = {
        acc.allocation_id: acc
        for ph in low_alias.candidates[0].plan.kernels[0].all_phases
        for acc in ph.memory_accesses
    }
    ar_lo = mems_alias["ViewLo"].access_relation
    ar_hi = mems_alias["ViewHi"].access_relation
    assert ar_lo is not None and ar_hi is not None
    assert ar_lo.storage_base == "SharedBuf4K"
    assert ar_hi.storage_base == "SharedBuf4K"
    assert ar_lo.storage_base == ar_hi.storage_base
    assert ar_lo.origin_bits == 0
    assert ar_hi.origin_bits == 16384

    signed_ar = replace(ar_hi, origin_bits=-256)
    assert AccessRelation.from_dict(signed_ar.to_dict()).origin_bits == -256

    # Part 2: Per-parent `segment_lengths` preservation for `(16, 0, 48, 32)` vs `(0, 32, 16, 48)`
    seg_spec, _ = dict((t, (s, b)) for t, s, b in _build_seven_diverse_workloads())[
        "segmented_and_multislot_scan"
    ]
    bind_a = WorkloadBinding(segment_lengths={"s": (16, 0, 48, 32)})
    bind_b = WorkloadBinding(segment_lengths={"s": (0, 32, 16, 48)})
    low_seg_a = lower_workload_to_plans(analyze_workload(seg_spec, binding=bind_a), c550_hw, default_ctx, max_candidates=8)
    low_seg_b = lower_workload_to_plans(analyze_workload(seg_spec, binding=bind_b), c550_hw, default_ctx, max_candidates=8)

    tm_seg_a = low_seg_a.candidates[0].plan.kernels[0].grid.task_mapping
    tm_seg_b = low_seg_b.candidates[0].plan.kernels[0].grid.task_mapping
    assert tm_seg_a is not None and tm_seg_b is not None
    assert tm_seg_a.segment_lengths == (("s", (16, 0, 48, 32)),)
    assert tm_seg_b.segment_lengths == (("s", (0, 32, 16, 48)),)
    assert low_seg_a.candidates[0].canonical_signature != low_seg_b.candidates[0].canonical_signature

    seg_x_ar_a = next(
        acc.access_relation
        for ph in low_seg_a.candidates[0].plan.kernels[0].all_phases
        for acc in ph.memory_accesses
        if acc.allocation_id == "SegX"
    )
    assert seg_x_ar_a is not None
    assert seg_x_ar_a.segment_lengths == (("s", (16, 0, 48, 32)),)

    # Part 3: `4096^3` BF16 single-operand staging (`stage_lhs_only`, `stage_rhs_only`), `split_k=16`, & `occ=5` clamp!
    spec_4096 = dict((t, (s, b)) for t, s, b in _build_seven_diverse_workloads())["dense_4096"][0]
    low_4096 = lower_workload_to_plans(analyze_workload(spec_4096), c550_hw, default_ctx)
    params_4096 = [c.strategy_params["region_0"] for c in low_4096.candidates]

    scopes_4096 = {p["staging_scope"] for p in params_4096}
    assert {"direct_register", "stage_both", "stage_lhs_only", "stage_rhs_only"} <= scopes_4096
    assert {1, 2, 4, 8, 16} <= {p["split_k"] for p in params_4096}
    assert 5 in {p["residency_limit"] for p in params_4096}

    # Specifically verify `256x128x64` / `128x256x64` single-operand staging fits in 32 KiB SMEM -> >= 2 CTAs/CU!
    half_staged_32k = [
        c
        for c in low_4096.candidates
        if (
            c.strategy_params["region_0"]["tile_m"],
            c.strategy_params["region_0"]["tile_n"],
            c.strategy_params["region_0"]["tile_k"],
        )
        in {(256, 128, 64), (128, 256, 64)}
        and c.strategy_params["region_0"]["staging_scope"] in {"stage_lhs_only", "stage_rhs_only"}
        and c.plan.kernels[0].live_values.total_shared_bytes <= 32768
    ]
    assert len(half_staged_32k) >= 2
    assert any(
        evaluate_residency(c.plan.kernels[0].grid, c.plan.kernels[0].live_values, c550_hw).capacity_blocks_per_cu >= 2
        for c in half_staged_32k
    )
