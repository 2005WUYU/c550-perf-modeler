"""Comprehensive CPU-only test suite for R2-A transforms, generic lowering, and independent legality."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import pytest

from gpu_perf_sim.analysis import AnalyzedWorkload, analyze_workload
from gpu_perf_sim.op_sim.plans import InstructionGroup, KernelPlan, LoopPhase, MemoryAccess, ProgramPlan
from gpu_perf_sim.op_sim.predict import simulate
from gpu_perf_sim.op_sim.profile import HardwareProfile
from gpu_perf_sim.op_sim.specs import ExecutionContext, TemporaryAllocation
from gpu_perf_sim.spec import (
    Axis,
    BitEncoding,
    BitExtract,
    ConstInt,
    ConstVal,
    Domain,
    DType,
    Fold,
    IndexContract,
    LetBinding,
    Load,
    NumericalContract,
    Prev,
    Reduce,
    Scan,
    SegmentedAxis,
    SignExtend,
    StateAt,
    StateSlot,
    StoreOutput,
    TensorView,
    Unary,
    WorkloadBinding,
    WorkloadSpec,
    alpha_rename_binding,
    alpha_rename_workload,
    ax,
    indirect,
)
from gpu_perf_sim.strategy import (
    GRAMMAR_VERSION,
    AlgebraicCertificate,
    LocalFacts,
    Rewrite,
    RewriteSite,
    ValuePort,
    canonical_plan_signature,
    compute_peak_workspace_bytes,
    discover_local_rewrites,
    extract_hardware_capabilities,
    extract_rewrite_sites,
    lower_workload_to_plans,
    register_local_rule,
    registered_local_rule_ids,
    verify_plan_legality,
    verify_rewrite_certificate,
    workload_to_operator_spec,
)
import importlib.util

_GATE2_PATH = Path(__file__).resolve().parent / "test_gate2_purity.py"
_GATE2_SPEC = importlib.util.spec_from_file_location("_gate2_purity_mod", _GATE2_PATH)
assert _GATE2_SPEC is not None and _GATE2_SPEC.loader is not None
_GATE2_MOD = importlib.util.module_from_spec(_GATE2_SPEC)
_GATE2_SPEC.loader.exec_module(_GATE2_MOD)

ALL_FORBIDDEN_LEXICAL_TOKENS = _GATE2_MOD.ALL_FORBIDDEN_LEXICAL_TOKENS
scan_forbidden_imports = _GATE2_MOD.scan_forbidden_imports
scan_g2_2_transforms_interface_purity = _GATE2_MOD.scan_g2_2_transforms_interface_purity
scan_lexical_tokens = _GATE2_MOD.scan_lexical_tokens
scan_statement_count_dispatch = _GATE2_MOD.scan_statement_count_dispatch

REPO_ROOT = Path(__file__).resolve().parents[1]
STRATEGY_DIR = REPO_ROOT / "src" / "gpu_perf_sim" / "strategy"
C550_PROFILE_PATH = REPO_ROOT / "profiles" / "metax" / "c550_hw_profile_v1_1.json"


@pytest.fixture(scope="module")
def c550_hw() -> HardwareProfile:
    return HardwareProfile.from_json(C550_PROFILE_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def foreign_hw(c550_hw: HardwareProfile) -> HardwareProfile:
    """Synthetic foreign GPU HardwareProfile (wave_width=32, CU=132, smem=232448 B, fp8 matrix supported)."""
    raw = copy.deepcopy(c550_hw.to_dict())
    raw["profile_id"] = "synthetic-foreign-w32-cu132-fp8-v1"
    raw["target"] = {
        "vendor": "synthetic_foreign",
        "architecture": "foreign_sm90_like",
        "device_id": "synthetic_w32_132cu",
        "partition_id": "default",
    }
    raw["core"]["compute_unit_count"]["value"] = 132
    raw["core"]["wave_width"]["value"] = 32
    raw["core"]["subgroup_contract"]["value"]["wave_width"] = 32
    raw["core"]["subgroup_contract"]["value"]["ballot_bits"] = 32
    raw["core"]["max_shared_bytes_per_block"]["value"] = 232448
    if (
        isinstance(raw.get("refinements"), dict)
        and isinstance(raw["refinements"].get("residency_topology"), dict)
    ):
        for sp in raw["refinements"]["residency_topology"].get("shared_memory_pools", ()):
            if isinstance(sp, dict):
                sp["capacity_bytes"] = 232448

    # Enable FP8 matrix mode on foreign hardware with 16x16x32 atom
    raw["core"]["matrix_modes"]["value"]["fp8_mma"] = {
        "accumulator_dtype": "fp32",
        "dependent_latency_cycles": 16.0,
        "dependent_latency_ns": 10.0,
        "evidence_ids": ["synthetic.mma.16x16x32_fp8"],
        "input_dtype": "fp8",
        "isa_mnemonic": "mma_16x16x32_fp8",
        "issuer_scope": "wave",
        "math_ops_per_wave_inst": 16384,
        "ops_per_cycle_per_cu": 4096.0,
        "participant_scope": "wave32",
        "status": "measured",
        "support": "supported",
        "sustained_tflops_or_tops": 980.0,
        "tile_mnk": [16, 16, 32],
        "wave_insts_per_cycle_per_cu": 0.25,
    }
    return HardwareProfile.from_dict(raw)


@pytest.fixture(scope="module")
def default_ctx() -> ExecutionContext:
    return ExecutionContext(context_id="r2_strategy_test_ctx")


# ===========================================================================
# 1. GATE-2 G2.1 & G2.2 PURITY ON ALL CREATED strategy/*.py FILES
# ===========================================================================


def test_strategy_package_gate2_g2_1_and_g2_2_purity() -> None:
    expected_files = {"__init__.py", "transforms.py", "lowering.py", "legality.py"}
    py_files = sorted(STRATEGY_DIR.glob("*.py"))
    assert {p.name for p in py_files} >= expected_files

    for py_path in py_files:
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        src = py_path.read_text(encoding="utf-8")

        assert scan_forbidden_imports(src, rel) == []
        assert scan_statement_count_dispatch(src, rel) == []
        assert scan_lexical_tokens(src, rel, ALL_FORBIDDEN_LEXICAL_TOKENS) == []

        if py_path.name == "transforms.py":
            assert scan_g2_2_transforms_interface_purity(src, rel) == []


# ===========================================================================
# 2. LOCAL ALGEBRAIC REWRITES (POSITIVE / NEGATIVE / EMBEDDING INVARIANCE)
# ===========================================================================


def test_local_rewrites_positive_negative_and_certificate_verifier() -> None:
    assert set(registered_local_rule_ids()) >= {
        "producer_consumer_fusion",
        "bilinear_reduction_tiling",
        "reduction_reassociation",
        "intermediate_elimination",
    }

    # (a) producer_consumer_fusion: single non-live consumer -> inline fusion (preserves_materialized_output=False)
    port_in = ValuePort("X", DType.FP32, ("r", "c"))
    port_single = ValuePort("h", DType.FP32, ("r", "c"), is_live_output=False, consumer_count=1)
    site_single = RewriteSite(
        site_id="edge:h->Y",
        site_kind="producer_consumer_edge",
        root=("h", "Y"),
        inputs=(port_in,),
        outputs=(port_single,),
        facts=LocalFacts(
            domain_axes=("r", "c"),
            active_points=128,
            producer_domain_compatible=True,
            has_dependence_cycle=False,
            has_aliasing_update=False,
        ),
        numerics=NumericalContract(),
    )
    rws_single = discover_local_rewrites(site_single)
    assert any(rw.rule_id == "identity_baseline" for rw in rws_single)
    fus_single = [rw for rw in rws_single if rw.rule_id == "producer_consumer_fusion"]
    assert len(fus_single) == 1
    assert fus_single[0].preserves_materialized_output is False
    assert verify_rewrite_certificate(site_single, fus_single[0]) == (True, ())

    # (b) producer_consumer_fusion: live output OR multi-consumer -> MUST preserve materialized output!
    for port_shared in (
        ValuePort("MidOut", DType.FP32, ("r", "c"), is_live_output=True, consumer_count=1),
        ValuePort("SharedLet", DType.FP32, ("r", "c"), is_live_output=False, consumer_count=2),
    ):
        site_shared = replace(site_single, outputs=(port_shared,))
        rws_shared = discover_local_rewrites(site_shared)
        fus_shared = [rw for rw in rws_shared if rw.rule_id == "producer_consumer_fusion"]
        assert len(fus_shared) == 1
        assert fus_shared[0].preserves_materialized_output is True
        assert verify_rewrite_certificate(site_shared, fus_shared[0]) == (True, ())

        # Forged certificate trying to delete shared/live output MUST be rejected!
        forged_delete = replace(fus_shared[0], preserves_materialized_output=False)
        ok_forged, reasons_forged = verify_rewrite_certificate(site_shared, forged_delete)
        assert ok_forged is False
        assert any("preserves_materialized_output=True" in r for r in reasons_forged)

        # intermediate_elimination on live/multi-consumer port MUST reject!
        iv_shared = RewriteSite(
            site_id="iv:shared",
            site_kind="intermediate_value",
            root="shared",
            inputs=(port_in,),
            outputs=(port_shared,),
            facts=site_shared.facts,
            numerics=NumericalContract(),
        )
        assert not any(
            rw.rule_id == "intermediate_elimination" for rw in discover_local_rewrites(iv_shared)
        )

    # (c) producer_consumer_fusion with aliasing update -> MUST reject!
    site_alias = replace(
        site_single,
        facts=replace(site_single.facts, has_aliasing_update=True),
    )
    assert not any(
        rw.rule_id == "producer_consumer_fusion" for rw in discover_local_rewrites(site_alias)
    )
    ok_alias_forge, _ = verify_rewrite_certificate(site_alias, fus_single[0])
    assert ok_alias_forge is False

    # (d) bilinear_reduction_tiling & reduction_reassociation: legal vs deterministic rejection!
    bilin_site = RewriteSite(
        site_id="bilinear:C:0",
        site_kind="bilinear_reduction",
        root="C",
        inputs=(
            ValuePort("A", DType.BF16, ("m", "k")),
            ValuePort("B", DType.BF16, ("n", "k")),
        ),
        outputs=(ValuePort("C", DType.FP32, ("m", "n"), is_live_output=True),),
        facts=LocalFacts(
            domain_axes=("m", "n"),
            reduction_axes=("k",),
            active_points=65536,
            is_bilinear_reduction=True,
            combine_op="sum",
        ),
        numerics=NumericalContract.standard(DType.BF16, DType.FP32),
    )
    bilin_rws = discover_local_rewrites(bilin_site)
    rule_ids = {rw.rule_id for rw in bilin_rws}
    assert {"identity_baseline", "bilinear_reduction_tiling", "reduction_reassociation"} <= rule_ids
    reassoc_rw = next(rw for rw in bilin_rws if rw.rule_id == "reduction_reassociation")

    for det_contract in (
        NumericalContract.standard(DType.BF16, DType.FP32, require_deterministic_reduction=True),
        NumericalContract.standard(DType.BF16, DType.FP32, require_bitwise_determinism=True),
        NumericalContract.standard(DType.BF16, DType.FP32, allow_split_reduction=False),
        NumericalContract.standard(DType.BF16, DType.FP32, allow_reassociation=False),
    ):
        det_site = replace(bilin_site, numerics=det_contract)
        det_rws = discover_local_rewrites(det_site)
        assert not any(rw.rule_id == "reduction_reassociation" for rw in det_rws)
        # Tiling without split reassociation remains legal
        assert any(rw.rule_id == "bilinear_reduction_tiling" for rw in det_rws)
        # Forging the reassociation rewrite against the strict numerical site MUST fail verifier!
        ok_det, reasons_det = verify_rewrite_certificate(det_site, reassoc_rw)
        assert ok_det is False
        assert len(reasons_det) >= 1

    # Non-associative combine_op="custom" MUST also reject reduction_reassociation
    non_assoc_site = replace(
        bilin_site,
        site_kind="reduction",
        facts=replace(bilin_site.facts, is_bilinear_reduction=False, combine_op="custom"),
    )
    assert not any(
        rw.rule_id == "reduction_reassociation" for rw in discover_local_rewrites(non_assoc_site)
    )


def test_extensible_local_rule_registry_and_embedding_invariance() -> None:
    # Verify custom rule registration works on a bit_decode_edge site without affecting core rules
    def _custom_bit_decode_rule(site: RewriteSite) -> Tuple[Rewrite, ...]:
        if site.site_kind != "bit_decode_edge":
            return ()
        cert = AlgebraicCertificate(
            rule_id="test_bit_unpack_hoist",
            law_name="bitfield_homomorphism",
            premises=("bit_decode_edge_site",),
            obligations=("preserve_twos_complement_value",),
        )
        pmap = {p.port_id: p.port_id for p in site.inputs + site.outputs}
        return (
            Rewrite(
                rule_id="test_bit_unpack_hoist",
                site_id=site.site_id,
                replacement_kind="register_bit_unpack",
                parameters={"bits": 4},
                port_mapping=pmap,
                proof=cert,
            ),
        )

    def _custom_bit_decode_verifier(site: RewriteSite, rewrite: Rewrite) -> Tuple[bool, Tuple[str, ...]]:
        reasons: List[str] = []
        if site.site_kind != "bit_decode_edge":
            reasons.append("test_bit_unpack_hoist requires site_kind == 'bit_decode_edge'")
        if rewrite.replacement_kind != "register_bit_unpack":
            reasons.append(f"unexpected replacement_kind {rewrite.replacement_kind!r}")
        if rewrite.parameters.get("bits") != 4:
            reasons.append("test_bit_unpack_hoist requires parameters['bits'] == 4")
        return (len(reasons) == 0, tuple(reasons))

    from gpu_perf_sim.strategy import registered_local_rule_ids

    if "test_bit_unpack_hoist" not in registered_local_rule_ids():
        register_local_rule(
            "test_bit_unpack_hoist",
            _custom_bit_decode_rule,
            verifier=_custom_bit_decode_verifier,
            allowed_replacement_kinds=("register_bit_unpack",),
        )
    bd_site = RewriteSite(
        site_id="bd:0",
        site_kind="bit_decode_edge",
        root="W",
        inputs=(ValuePort("W", DType.UINT32, ("n", "k")),),
        outputs=(ValuePort("W_dec", DType.FP16, ("n", "k")),),
        facts=LocalFacts(domain_axes=("n", "k")),
        numerics=NumericalContract(),
    )
    bd_rws = discover_local_rewrites(bd_site)
    assert any(rw.rule_id == "test_bit_unpack_hoist" for rw in bd_rws)

    # Embedding Invariance: LocalAlternatives(r) == Project_r(LocalAlternatives(Embed(r)))
    spec_r = WorkloadSpec(
        name="sub_region_r",
        axes=(Axis("r", 32), Axis("c", 64)),
        tensors=(
            TensorView("InX", (32, 64), DType.FP32, "input"),
            TensorView("OutY", (32,), DType.FP32, "output"),
        ),
        body=(
            LetBinding("shifted", Domain(("r", "c")), Unary("exp", Load("InX", (ax("r"), ax("c"))))),
            StoreOutput(
                "OutY",
                (ax("r"),),
                Reduce("c", "sum", Load("InX", (ax("r"), ax("c"))) * ConstVal(0.5, DType.FP32))
                + Reduce("c", "max", Unary("neg", Load("InX", (ax("r"), ax("c"))))),
                Domain(("r",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    # Better yet: shifted consumed directly by OutY so producer_consumer_edge & intermediate_value both fire!
    from gpu_perf_sim.spec import Var

    spec_r = WorkloadSpec(
        name="sub_region_r",
        axes=(Axis("r", 32), Axis("c", 64)),
        tensors=(
            TensorView("InX", (32, 64), DType.FP32, "input"),
            TensorView("OutY", (32,), DType.FP32, "output"),
        ),
        body=(
            LetBinding("shifted", Domain(("r", "c")), Unary("exp", Load("InX", (ax("r"), ax("c"))))),
            StoreOutput(
                "OutY",
                (ax("r"),),
                Reduce("c", "sum", Var("shifted", (ax("r"), ax("c")))),
                Domain(("r",)),
            ),
        ),
        numerics=NumericalContract(),
    )

    # Embed `spec_r` with unrelated sibling statements BOTH prepended before and appended after!
    spec_embed = WorkloadSpec(
        name="embedded_super_graph",
        axes=(
            Axis("p", 16),
            Axis("q", 16),
            Axis("r", 32),
            Axis("c", 64),
            Axis("u", 64),
        ),
        tensors=(
            TensorView("SibA", (16, 16), DType.FP16, "input"),
            TensorView("SibOut0", (16, 16), DType.FP16, "output"),
            TensorView("InX", (32, 64), DType.FP32, "input"),
            TensorView("OutY", (32,), DType.FP32, "output"),
            TensorView("SibB", (64,), DType.FP32, "input"),
            TensorView("SibOut1", (64,), DType.FP32, "output"),
        ),
        body=(
            # Prepended unrelated sibling statement
            StoreOutput(
                "SibOut0",
                (ax("p"), ax("q")),
                Unary("neg", Load("SibA", (ax("p"), ax("q")))),
                Domain(("p", "q")),
            ),
            # Exact embedded region `r`
            LetBinding("shifted", Domain(("r", "c")), Unary("exp", Load("InX", (ax("r"), ax("c"))))),
            StoreOutput(
                "OutY",
                (ax("r"),),
                Reduce("c", "sum", Var("shifted", (ax("r"), ax("c")))),
                Domain(("r",)),
            ),
            # Appended unrelated sibling DAG
            LetBinding("sib_tmp", Domain(("u",)), Unary("tanh", Load("SibB", (ax("u"),)))),
            StoreOutput("SibOut1", (ax("u"),), Var("sib_tmp", (ax("u"),)), Domain(("u",))),
        ),
        numerics=NumericalContract(),
    )

    sites_r, _, _ = extract_rewrite_sites(analyze_workload(spec_r))
    sites_embed, _, _ = extract_rewrite_sites(analyze_workload(spec_embed))

    def _project_rewrites(rws: Tuple[Rewrite, ...]) -> Tuple[Any, ...]:
        return tuple(
            (
                rw.rule_id,
                rw.replacement_kind,
                dict(rw.parameters),
                dict(rw.port_mapping),
                rw.proof,
                rw.preserves_materialized_output,
            )
            for rw in rws
        )

    local_alts_r = {
        s.site_id.local_projection_key: _project_rewrites(discover_local_rewrites(s))  # type: ignore[union-attr]
        for s in sites_r
    }
    embed_alts_all = {
        s.site_id.local_projection_key: _project_rewrites(discover_local_rewrites(s))  # type: ignore[union-attr]
        for s in sites_embed
    }
    projected_embed = {pkey: embed_alts_all[pkey] for pkey in local_alts_r}

    assert set(local_alts_r.keys()) <= set(embed_alts_all.keys())
    assert local_alts_r == projected_embed


# ===========================================================================
# 3. WORKSPACE LIVENESS (5 ASTRA R3 C4 SCENARIOS) & LEGALITY MUTATION TESTS
# ===========================================================================


def test_workspace_liveness_five_astra_r3_c4_scenarios(
    c550_hw: HardwareProfile,
) -> None:
    mib = 1024 * 1024

    # Scenario 1: 8 MiB scratch buffer read 100x in a loop -> 8 MiB (NEVER 800 MiB cumulative traffic!)
    ta_loop = (
        TemporaryAllocation(
            allocation_id="scratch_8m",
            device_id=0,
            aligned_bytes=8 * mib,
            storage_region="reg_loop",
            acquire_event=0,
            release_event=1,
        ),
    )
    peak_1, per_dev_1 = compute_peak_workspace_bytes(ta_loop)
    assert peak_1 == 8 * mib
    assert per_dev_1 == ((0, 8 * mib),)

    # Also verify a lowered/constructed 100-iteration LoopPhase reading scratch_8m still reports 8 MiB peak!
    spec_io = WorkloadSpec(
        name="scratch_loop_check",
        axes=(Axis("i", 1024),),
        tensors=(
            TensorView("X", (1024,), DType.FP32, "input"),
            TensorView("Y", (1024,), DType.FP32, "output"),
        ),
        body=(StoreOutput("Y", (ax("i"),), Load("X", (ax("i"),)), Domain(("i",))),),
        numerics=NumericalContract(),
    )
    aw_io = analyze_workload(spec_io)
    res_io = lower_workload_to_plans(aw_io, c550_hw, ExecutionContext(context_id="ws_loop"))
    base_plan = res_io.candidates[0].plan
    kp0 = base_plan.kernels[0]
    ph0 = kp0.loop_phases[0]
    scratch_acc = replace(
        ph0.memory_accesses[0],
        access_id="loop_100x_scratch_read",
        allocation_id="scratch_8m",
        direction="read",
        unique_bytes=8 * mib,
        allocated_bytes=8 * mib,
        issued_bytes_per_cta=8 * mib,
        issued_byte_scope="per_cta_per_iteration",
        access_role="scratch",
        allocation_ownership="scratch",
        access_relation=replace(ph0.memory_accesses[0].access_relation, allocation_id="scratch_8m", tensor_shape=(2 * mib,)),  # type: ignore[arg-type]
    )
    ph_100 = replace(ph0, iterations=100, memory_accesses=ph0.memory_accesses + (scratch_acc,))
    plan_100 = replace(
        base_plan,
        kernels=(replace(kp0, loop_phases=(ph_100,)),),
        temporary_allocations=ta_loop,
    )
    cert_100 = verify_plan_legality(aw_io, plan_100, c550_hw, ExecutionContext(context_id="ws_loop"))
    assert cert_100.is_legal is True
    assert cert_100.peak_workspace_bytes == 8 * mib

    # Scenario 2: Sequential non-overlapping [0, 1) 8 MiB + [1, 2) 12 MiB -> 12 MiB!
    peak_2, per_dev_2 = compute_peak_workspace_bytes(
        (
            TemporaryAllocation("buf_a", 0, 8 * mib, "reg_a", 0, 1),
            TemporaryAllocation("buf_b", 0, 12 * mib, "reg_b", 1, 2),
        )
    )
    assert peak_2 == 12 * mib
    assert per_dev_2 == ((0, 12 * mib),)

    # Scenario 3: Simultaneous overlapping [0, 2) 8 MiB + [1, 2) 12 MiB -> 20 MiB!
    peak_3, per_dev_3 = compute_peak_workspace_bytes(
        (
            TemporaryAllocation("buf_a", 0, 8 * mib, "reg_a", 0, 2),
            TemporaryAllocation("buf_b", 0, 12 * mib, "reg_b", 1, 2),
        )
    )
    assert peak_3 == 20 * mib
    assert per_dev_3 == ((0, 20 * mib),)

    # Scenario 4: Aliased views of the same 8 MiB storage_region -> 8 MiB!
    peak_4, per_dev_4 = compute_peak_workspace_bytes(
        (
            TemporaryAllocation("view_0", 0, 8 * mib, "shared_pool_region_0", 0, 2),
            TemporaryAllocation("view_1", 0, 8 * mib, "shared_pool_region_0", 0, 2),
        )
    )
    assert peak_4 == 8 * mib
    assert per_dev_4 == ((0, 8 * mib),)

    # Scenario 5: Pure I/O (empty temporary_allocations) -> 0!
    peak_5, per_dev_5 = compute_peak_workspace_bytes(())
    assert peak_5 == 0
    assert per_dev_5 == ()


def test_legality_verifier_catches_all_seven_negative_mutations(
    c550_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    spec = WorkloadSpec(
        name="legality_mutation_target",
        axes=(Axis("m", 64), Axis("n", 64), Axis("k", 256)),
        tensors=(
            TensorView("A", (64, 256), DType.BF16, "input"),
            TensorView("B", (64, 256), DType.BF16, "input"),
            TensorView("C", (64, 64), DType.FP32, "output"),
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
    aw = analyze_workload(spec)
    res = lower_workload_to_plans(aw, c550_hw, default_ctx)
    assert res.total_unique_legal > 0
    assert res.total_rejected_illegal == 0

    # Valid plans pass 100%
    for cand in res.candidates:
        cert_ok = verify_plan_legality(
            aw,
            cand.plan,
            c550_hw,
            default_ctx,
            applied_rewrites=cand.applied_rewrites,
            rewrite_sites=res.rewrite_sites_by_id,
        )
        assert cert_ok.is_legal is True

    single_k_cand = next(c for c in res.candidates if c.plan.num_kernels == 1)
    split_k_cand = next(c for c in res.candidates if c.plan.num_kernels == 2)
    valid_plan = single_k_cand.plan
    kp0 = valid_plan.kernels[0]

    # Mutation (a): Dropped output tensor from output_producer_events / produced_tensors
    mut_a = replace(
        valid_plan,
        output_producer_events=(),
        kernels=(replace(kp0, produced_tensors=()),),
    )
    cert_a = verify_plan_legality(aw, mut_a, c550_hw, default_ctx)
    assert not cert_a.is_legal
    assert any("missing from ProgramPlan.output_producer_events" in v for v in cert_a.violations)

    # Mutation (b): Missing output slice (unique_bytes cut in half!)
    epi0 = kp0.epilogue_phases[0]
    w_acc0 = epi0.memory_accesses[0]
    mut_w_acc = replace(w_acc0, unique_bytes=w_acc0.unique_bytes // 2)
    mut_b = replace(
        valid_plan,
        kernels=(replace(kp0, epilogue_phases=(replace(epi0, memory_accesses=(mut_w_acc,)),)),),
    )
    cert_b = verify_plan_legality(aw, mut_b, c550_hw, default_ctx)
    assert not cert_b.is_legal
    assert any("coverage mismatch" in v for v in cert_b.violations)

    # Mutation (c): Illegal split-reduction under deterministic NumericalContract
    spec_det = replace(
        spec,
        numerics=NumericalContract.standard(
            DType.BF16,
            DType.FP32,
            require_deterministic_reduction=True,
        ),
    )
    aw_det = analyze_workload(spec_det)
    cert_c = verify_plan_legality(aw_det, split_k_cand.plan, c550_hw, default_ctx)
    assert not cert_c.is_legal
    assert any("require_deterministic_reduction" in v for v in cert_c.violations)

    # Mutation (d): Unsupported matrix dtype (`fp8` on C550 v1.1)
    loop0 = kp0.loop_phases[0]
    bad_fp8_inst = InstructionGroup(
        group_id="illegal_fp8_mma",
        op_class="fp8_mma",
        count_per_wave=64.0,
        unit_kind="matrix_math_op",
        dtype="fp8",
        dependency_depth=1,
    )
    mut_d = replace(
        valid_plan,
        kernels=(replace(kp0, loop_phases=(replace(loop0, instructions=(bad_fp8_inst,)),)),),
    )
    cert_d = verify_plan_legality(aw, mut_d, c550_hw, default_ctx)
    assert not cert_d.is_legal
    assert any("Unsupported matrix instruction" in v for v in cert_d.violations)

    # Mutation (e): Shared memory > max_shared_bytes_per_block (65536 on C550)
    mut_e = replace(
        valid_plan,
        kernels=(
            replace(
                kp0,
                live_values=replace(kp0.live_values, shared_dynamic_bytes=70_000),
            ),
        ),
    )
    cert_e = verify_plan_legality(aw, mut_e, c550_hw, default_ctx)
    assert not cert_e.is_legal
    assert any("max_shared_bytes_per_block" in v for v in cert_e.violations)

    # Mutation (f): Threads > max_threads_per_block (1024 on C550)
    mut_f = replace(
        valid_plan,
        kernels=(
            replace(
                kp0,
                grid=replace(kp0.grid, threads_per_cta=2048),
            ),
        ),
    )
    cert_f = verify_plan_legality(aw, mut_f, c550_hw, default_ctx)
    assert not cert_f.is_legal
    assert any("max_threads_per_block" in v for v in cert_f.violations)

    # Mutation (g): Verified workspace peak > ExecutionContext.workspace_limit_bytes
    assert split_k_cand.legality.peak_workspace_bytes > 0
    tight_ctx = ExecutionContext(
        context_id="tight_ws",
        workspace_limit_bytes=split_k_cand.legality.peak_workspace_bytes - 1,
    )
    cert_g = verify_plan_legality(aw, split_k_cand.plan, c550_hw, tight_ctx)
    assert not cert_g.is_legal
    assert any("workspace_limit_bytes" in v for v in cert_g.violations)


# ===========================================================================
# 4. SEVEN DIVERSE PURE-MATH WORKLOADS LOWERING & INVARIANT CHECKS
# ===========================================================================


def _build_seven_diverse_workloads() -> List[Tuple[str, WorkloadSpec, WorkloadBinding | None]]:
    workloads: List[Tuple[str, WorkloadSpec, WorkloadBinding | None]] = []

    # 1. Dense 4096x4096x4096 BF16 contraction
    w1 = WorkloadSpec(
        name="w1_dense_4096_contraction",
        axes=(Axis("m", 4096), Axis("n", 4096), Axis("k", 4096)),
        tensors=(
            TensorView("A", (4096, 4096), DType.BF16, "input"),
            TensorView("B", (4096, 4096), DType.BF16, "input"),
            TensorView("C", (4096, 4096), DType.BF16, "output"),
        ),
        body=(
            StoreOutput(
                "C",
                (ax("m"), ax("n")),
                Unary(
                    "cast",
                    Reduce(
                        "k",
                        "sum",
                        Unary("cast", Load("A", (ax("m"), ax("k"))), DType.FP32)
                        * Unary("cast", Load("B", (ax("n"), ax("k"))), DType.FP32),
                    ),
                    DType.BF16,
                ),
                Domain(("m", "n")),
            ),
        ),
        numerics=NumericalContract.standard(DType.BF16, DType.FP32),
    )
    workloads.append(("dense_4096", w1, None))

    # 2. Skinny contraction (M=16, N=4096, K=4096)
    w2 = WorkloadSpec(
        name="w2_skinny_16x4096x4096",
        axes=(Axis("m", 16), Axis("n", 4096), Axis("k", 4096)),
        tensors=(
            TensorView("A", (16, 4096), DType.FP16, "input"),
            TensorView("B", (4096, 4096), DType.FP16, "input"),
            TensorView("C", (16, 4096), DType.FP16, "output"),
        ),
        body=(
            StoreOutput(
                "C",
                (ax("m"), ax("n")),
                Unary(
                    "cast",
                    Reduce(
                        "k",
                        "sum",
                        Unary("cast", Load("A", (ax("m"), ax("k"))), DType.FP32)
                        * Unary("cast", Load("B", (ax("n"), ax("k"))), DType.FP32),
                    ),
                    DType.FP16,
                ),
                Domain(("m", "n")),
            ),
        ),
        numerics=NumericalContract.standard(DType.FP16, DType.FP32),
    )
    workloads.append(("skinny_16x4096x4096", w2, None))

    # 3. 2D dilated strided stencil (stride s=2, dilation d=2, window K=3x3)
    s_stride = 2
    d_dil = 2
    h_out, w_out = 64, 64
    kh, kw = 3, 3
    h_in = (h_out - 1) * s_stride + (kh - 1) * d_dil + 1  # 131
    w_in = (w_out - 1) * s_stride + (kw - 1) * d_dil + 1  # 131
    w3 = WorkloadSpec(
        name="w3_dilated_strided_2d_stencil",
        axes=(Axis("oh", h_out), Axis("ow", w_out), Axis("kh", kh), Axis("kw", kw)),
        tensors=(
            TensorView("Signal", (h_in, w_in), DType.FP32, "input"),
            TensorView("KernelW", (kh, kw), DType.FP32, "input"),
            TensorView("Filtered", (h_out, w_out), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Filtered",
                (ax("oh"), ax("ow")),
                Reduce(
                    ("kh", "kw"),
                    "sum",
                    Load("Signal", (ax("oh") * s_stride + ax("kh") * d_dil, ax("ow") * s_stride + ax("kw") * d_dil))
                    * Load("KernelW", (ax("kh"), ax("kw"))),
                ),
                Domain(("oh", "ow")),
            ),
        ),
        numerics=NumericalContract(),
    )
    workloads.append(("stencil_2d", w3, None))

    # 4. Multi-statement elementwise + reduction DAG
    from gpu_perf_sim.spec import Var

    w4 = WorkloadSpec(
        name="w4_multistmt_elem_reduction_dag",
        axes=(Axis("r", 256), Axis("c", 1024)),
        tensors=(
            TensorView("X", (256, 1024), DType.FP32, "input"),
            TensorView("Scale", (1024,), DType.FP32, "input"),
            TensorView("RowStat", (256,), DType.FP32, "output"),
            TensorView("ScaledOut", (256, 1024), DType.FP32, "output"),
        ),
        body=(
            LetBinding(
                "pre_act",
                Domain(("r", "c")),
                Unary("exp", Load("X", (ax("r"), ax("c"))) * Load("Scale", (ax("c"),))),
            ),
            LetBinding(
                "row_acc",
                Domain(("r",)),
                Reduce("c", "sum", Var("pre_act", (ax("r"), ax("c")))),
            ),
            StoreOutput(
                "RowStat",
                (ax("r"),),
                Unary("rsqrt", Var("row_acc", (ax("r"),)) + ConstVal(1e-5, DType.FP32)),
                Domain(("r",)),
            ),
            StoreOutput(
                "ScaledOut",
                (ax("r"), ax("c")),
                Var("pre_act", (ax("r"), ax("c"))) * Load("RowStat", (ax("r"),)),
                Domain(("r", "c")),
            ),
        ),
        numerics=NumericalContract(),
    )
    workloads.append(("multistmt_dag", w4, None))

    # 5. Indirect gather + reduction
    w5 = WorkloadSpec(
        name="w5_indirect_gather_reduction",
        axes=(Axis("b", 128), Axis("g", 16), Axis("d", 256)),
        tensors=(
            TensorView("Table", (4096, 256), DType.FP16, "input"),
            TensorView(
                "Indices",
                (128, 16),
                DType.INT32,
                "input",
                index_contract=IndexContract(lower_bound=0, upper_bound=4095),
            ),
            TensorView("Pooled", (128, 256), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Pooled",
                (ax("b"), ax("d")),
                Reduce(
                    "g",
                    "sum",
                    Unary("cast", Load("Table", (indirect("Indices", ax("b"), ax("g")), ax("d"))), DType.FP32),
                ),
                Domain(("b", "d")),
            ),
        ),
        numerics=NumericalContract.standard(DType.FP16, DType.FP32),
    )
    workloads.append(("indirect_gather_reduction", w5, None))

    # 6. Packed 4-bit BitExtract + SignExtend contraction
    enc4 = BitEncoding(
        storage_dtype=DType.UINT32,
        logical_dtype=DType.INT4,
        bits_per_element=4,
        signed=True,
        elements_per_word=8,
    )
    w_unpacked = Unary(
        "cast",
        SignExtend(
            BitExtract(Load("PackedW", (ax("n"), ax("k") // 8)), (ax("k") % 8) * 4, 4),
            4,
            DType.INT32,
        ),
        DType.FP16,
    ) * Load("GroupScale", (ax("n"), ax("k") // 64))
    w6 = WorkloadSpec(
        name="w6_packed_int4_contraction",
        axes=(Axis("m", 64), Axis("n", 1024), Axis("k", 1024)),
        tensors=(
            TensorView("ActIn", (64, 1024), DType.FP16, "input"),
            TensorView("PackedW", (1024, 128), DType.UINT32, "input", storage_encoding=enc4),
            TensorView("GroupScale", (1024, 16), DType.FP16, "input"),
            TensorView("OutProj", (64, 1024), DType.FP16, "output"),
        ),
        body=(
            StoreOutput(
                "OutProj",
                (ax("m"), ax("n")),
                Unary(
                    "cast",
                    Reduce(
                        "k",
                        "sum",
                        Unary("cast", Load("ActIn", (ax("m"), ax("k"))), DType.FP32)
                        * Unary("cast", w_unpacked, DType.FP32),
                    ),
                    DType.FP16,
                ),
                Domain(("m", "n")),
            ),
        ),
        numerics=NumericalContract.standard(DType.FP16, DType.FP32),
    )
    workloads.append(("packed_4bit_contraction", w6, None))

    # 7. Segmented ragged contraction + multi-slot Scan
    seg_len = SegmentedAxis("s", ("b",), 0, 128, static_upper_bound=128)
    slot_a = StateSlot(
        name="StateA",
        axes=(Axis("d0", 8), Axis("d1", 8)),
        dtype=DType.FP32,
        initial=ConstVal(0.0, DType.FP32),
        transition=(
            Load("Decay", (ax("b"), ax("t"))) * Prev("StateA", (ax("d0"), ax("d1")))
            + Load("U", (ax("b"), ax("t"), ax("d0"))) * Load("V", (ax("b"), ax("t"), ax("d1")))
        ),
    )
    slot_b = StateSlot(
        name="StateB",
        axes=(Axis("q0", 8),),
        dtype=DType.FP32,
        initial=ConstVal(0.0, DType.FP32),
        transition=Prev("StateB", (ax("q0"),)) + Load("U", (ax("b"), ax("t"), ax("q0"))),
    )
    w7 = WorkloadSpec(
        name="w7_segmented_contraction_and_multislot_scan",
        axes=(Axis("b", 4), seg_len, Axis("n", 64), Axis("k", 64), Axis("t", 32), Axis("d0", 8), Axis("d1", 8)),
        tensors=(
            TensorView("SegX", (4, 128, 64), DType.BF16, "input"),
            TensorView("SegW", (64, 64), DType.BF16, "input"),
            TensorView("SegOut", (4, 128, 64), DType.FP32, "output"),
            TensorView("Decay", (4, 32), DType.FP32, "input"),
            TensorView("U", (4, 32, 8), DType.FP32, "input"),
            TensorView("V", (4, 32, 8), DType.FP32, "input"),
            TensorView("FinalStateA", (4, 8, 8), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "SegOut",
                (ax("b"), ax("s"), ax("n")),
                Reduce(
                    "k",
                    "sum",
                    Unary("cast", Load("SegX", (ax("b"), ax("s"), ax("k"))), DType.FP32)
                    * Unary("cast", Load("SegW", (ax("n"), ax("k"))), DType.FP32),
                ),
                Domain(("b", "s", "n")),
            ),
            LetBinding(
                "scan_state",
                Domain(("b",)),
                Scan(axis="t", slots=(slot_a, slot_b), emit="final", order="fixed"),
            ),
            StoreOutput(
                "FinalStateA",
                (ax("b"), ax("d0"), ax("d1")),
                StateAt("scan_state", "StateA", ConstInt(32), (ax("b"), ax("d0"), ax("d1"))),
                Domain(("b", "d0", "d1")),
            ),
        ),
        numerics=NumericalContract.standard(DType.BF16, DType.FP32),
    )
    b7 = WorkloadBinding(segment_lengths={"s": (16, 0, 48, 32)})
    workloads.append(("segmented_and_multislot_scan", w7, b7))

    return workloads


def test_generic_lowering_across_seven_diverse_workloads(
    c550_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    workloads = _build_seven_diverse_workloads()
    by_tag = {tag: (spec, bind) for tag, spec, bind in workloads}

    # Universal structural & legality invariants across all 7 workloads
    results_by_tag: Dict[str, Any] = {}
    for tag, spec, bind in workloads:
        aw = analyze_workload(spec, binding=bind)
        res = lower_workload_to_plans(aw, c550_hw, default_ctx)
        results_by_tag[tag] = (aw, res)

        assert res.grammar_version == GRAMMAR_VERSION
        assert res.operator_spec.family == "generic"
        assert res.total_unique_legal >= 3, f"{tag} produced too few legal candidates: {res.total_unique_legal}"

        # Every candidate must carry unique canonical_signature, TaskMapping, AccessRelation, and legal certificate
        sigs = [c.canonical_signature for c in res.candidates]
        assert len(set(sigs)) == len(sigs)
        for cand in res.candidates:
            assert cand.legality.is_legal
            for kp in cand.plan.kernels:
                assert kp.grid.task_mapping is not None
                for ph in kp.all_phases:
                    for acc in ph.memory_accesses:
                        if acc.direction not in {"shared_read", "shared_write"}:
                            assert acc.access_relation is not None

        # Smoke-verify op_sim.predict.simulate evaluates lowered candidates without error
        sim_out = simulate(res.operator_spec, c550_hw, default_ctx, candidate_plans=[c.plan for c in res.candidates[:4]])
        assert sim_out.T_hw_attainable_us is not None and sim_out.T_hw_attainable_us > 0.0

    # --- Workload 1: Dense 4096^3 BF16 specific checks ---
    _, res_w1 = results_by_tag["dense_4096"]
    w1_params = [c.strategy_params["region_0"] for c in res_w1.candidates]
    tile_mn_pairs = {(p["tile_m"], p["tile_n"]) for p in w1_params}
    assert (128, 256) in tile_mn_pairs
    assert (256, 128) in tile_mn_pairs
    assert any(tm <= 64 and tn <= 64 for tm, tn in tile_mn_pairs)
    assert {p["swizzle_group"] for p in w1_params} >= {1, 4, 8}
    assert {p["staging_depth"] for p in w1_params if p["staging_mode"] == "async_global_to_shared"} >= {1, 2, 3}
    assert {p["split_k"] for p in w1_params} >= {1, 2, 4, 8}

    # --- Workload 2: Skinny 16x4096x4096 specific checks ---
    _, res_w2 = results_by_tag["skinny_16x4096x4096"]
    assert all(c.strategy_params["region_0"]["tile_m"] == 16 for c in res_w2.candidates)
    split_w2 = [c for c in res_w2.candidates if c.strategy_params["region_0"]["split_k"] > 1]
    assert len(split_w2) >= 3
    for sc in split_w2:
        assert sc.plan.num_kernels == 2
        assert len(sc.plan.temporary_allocations) == 1
        ta0 = sc.plan.temporary_allocations[0]
        assert (ta0.acquire_event, ta0.release_event) == (0, 2)

    # --- Workload 3: 2D dilated strided stencil specific halo window check `(T-1)*s + (K-1)*d + 1` ---
    _, res_w3 = results_by_tag["stencil_2d"]
    for cand in res_w3.candidates:
        kp = cand.plan.kernels[0]
        tm = kp.grid.task_mapping
        assert tm is not None and tm.task_axes == ("oh", "ow")
        t_h, t_w = tm.tile_extents
        expected_win = ((t_h - 1) * 2 + (3 - 1) * 2 + 1, (t_w - 1) * 2 + (3 - 1) * 2 + 1)
        sig_acc = next(
            acc
            for ph in kp.all_phases
            for acc in ph.memory_accesses
            if acc.allocation_id == "Signal"
        )
        assert sig_acc.access_relation is not None
        assert sig_acc.access_relation.dim_window_extents == expected_win
        assert sig_acc.access_relation.dim_axis_strides == (
            (("oh", 2), ("kh", 2)),
            (("ow", 2), ("kw", 2)),
        )

    # --- Workload 4: Multi-statement DAG unfused vs fused + TemporaryAllocation + output_producer_events ---
    _, res_w4 = results_by_tag["multistmt_dag"]
    unfused_w4 = [c for c in res_w4.candidates if not c.strategy_params["is_fused_partition"]]
    fused_w4 = [c for c in res_w4.candidates if c.strategy_params["is_fused_partition"]]
    assert len(unfused_w4) >= 1
    assert len(fused_w4) >= 1
    # Unfused baseline materializes LetBindings (`pre_act`, `row_acc`) with TemporaryAllocations
    assert any(len(c.plan.temporary_allocations) >= 2 for c in unfused_w4)
    # Fully or partially fused plans reduce kernel count and intermediate allocations while producing BOTH live outputs!
    assert min(c.plan.num_kernels for c in fused_w4) < min(
        c.plan.num_kernels for c in unfused_w4 if all(k.role == "single" for k in c.plan.kernels)
    )
    for cand in res_w4.candidates:
        produced_out_names = {t_name for t_name, _, _ in cand.plan.output_producer_events}
        assert produced_out_names == {"RowStat", "ScaledOut"}

    # --- Workload 5: Indirect gather + reduction specific checks ---
    _, res_w5 = results_by_tag["indirect_gather_reduction"]
    kp_w5 = res_w5.candidates[0].plan.kernels[0]
    mems_w5 = {acc.allocation_id: acc for ph in kp_w5.all_phases for acc in ph.memory_accesses}
    assert mems_w5["Indices"].access_role == "metadata"
    assert mems_w5["Table"].is_indirect is True
    assert mems_w5["Table"].lane_address_pattern == "indirect_gather"
    assert mems_w5["Table"].address_dependency_kind == "indexed_lookup"
    assert mems_w5["Table"].access_relation is not None
    assert mems_w5["Table"].access_relation.access_class == "value_dependent_bounded"

    # --- Workload 6: Packed 4-bit BitExtract + SignExtend contraction checks ---
    _, res_w6 = results_by_tag["packed_4bit_contraction"]
    kp_w6 = res_w6.candidates[0].plan.kernels[0]
    loop_w6 = kp_w6.loop_phases[0]
    assert any(g.op_class == "int32_bit_unpack" for g in loop_w6.instructions)
    mems_w6 = {acc.allocation_id: acc for acc in loop_w6.memory_accesses}
    # PackedW has 1024 * 128 uint32 words = 524,288 bytes (exact 4-bit storage for 1024x1024!)
    assert mems_w6["PackedW"].unique_bytes == 1024 * 128 * 4
    assert mems_w6["PackedW"].access_relation is not None
    assert mems_w6["PackedW"].access_relation.dim_axis_divisors == ((), (("k", 8),))
    assert mems_w6["GroupScale"].access_relation is not None
    assert mems_w6["GroupScale"].access_relation.dim_axis_divisors == ((), (("k", 64),))

    # --- Workload 7: Segmented ragged contraction + multi-slot Scan checks ---
    aw_w7, res_w7 = results_by_tag["segmented_and_multislot_scan"]
    # Active segments (16, 0, 48, 32) -> 96 active (b, s) slices * 64 n = 6144 FP32 elements = 24,576 B!
    assert aw_w7.contractions[0].active_macs.estimate == float(96 * 64 * 64)
    for cand in res_w7.candidates:
        assert {t for t, _, _ in cand.plan.output_producer_events} == {"SegOut", "FinalStateA"}
        # Locate scan loop phase and confirm iterations == 32 and loop-carried iter_distance=1 edge!
        scan_phases = [
            ph
            for kp in cand.plan.kernels
            for ph in kp.loop_phases
            if ph.iterations == 32 and any(e.iter_distance == 1 and e.kind == "data" for e in ph.edges)
        ]
        assert len(scan_phases) == 1
        seg_writes = [
            acc
            for kp in cand.plan.kernels
            for ph in kp.all_phases
            for acc in ph.memory_accesses
            if acc.allocation_id == "SegOut" and acc.direction == "write"
        ]
        if len(seg_writes) == 1:
            assert seg_writes[0].unique_bytes == 96 * 64 * 4


# ===========================================================================
# 5. ALPHA-RENAMING INVARIANCE OF canonical_plan_signature
# ===========================================================================


def test_alpha_renaming_produces_identical_canonical_plan_signatures(
    c550_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    workloads = _build_seven_diverse_workloads()
    selected_tags = {"skinny_16x4096x4096", "stencil_2d", "multistmt_dag", "packed_4bit_contraction", "segmented_and_multislot_scan"}

    for tag, spec, bind in workloads:
        if tag not in selected_tags:
            continue
        ax_map = {a.name: f"zz_ax_{idx}_{a.name[::-1]}" for idx, a in enumerate(spec.all_axes())}
        tv_map = {t.name: f"qq_tv_{idx}_{t.name[::-1]}" for idx, t in enumerate(spec.tensors)}
        var_map: Dict[str, str] = {}
        slot_map: Dict[str, str] = {}
        for idx, st in enumerate(spec.body):
            if isinstance(st, LetBinding):
                var_map[st.name] = f"vv_let_{idx}"
                if isinstance(st.expr, Scan):
                    for s_i, sl in enumerate(st.expr.slots):
                        slot_map[sl.name] = f"ss_slot_{idx}_{s_i}"
                        for sa_i, sa in enumerate(sl.axes):
                            ax_map[sa.name] = f"zz_slax_{idx}_{s_i}_{sa_i}"

        renamed_spec = alpha_rename_workload(
            spec,
            axis_map=ax_map,
            tensor_map=tv_map,
            var_map=var_map,
            slot_map=slot_map,
            new_name=f"renamed_{spec.name}",
        )
        renamed_bind = alpha_rename_binding(bind, axis_map=ax_map) if bind is not None else None

        res_orig = lower_workload_to_plans(analyze_workload(spec, binding=bind), c550_hw, default_ctx)
        res_ren = lower_workload_to_plans(analyze_workload(renamed_spec, binding=renamed_bind), c550_hw, default_ctx)

        sigs_orig = [c.canonical_signature for c in res_orig.candidates]
        sigs_ren = [c.canonical_signature for c in res_ren.candidates]
        assert sigs_orig == sigs_ren, f"Alpha-renaming signature mismatch on {tag}"


# ===========================================================================
# 6. HARDWARE PORTABILITY TEST (C550 v1.1 vs SYNTHETIC FOREIGN w32/132CU/FP8)
# ===========================================================================


def test_hardware_portability_c550_vs_foreign_w32_fp8_profile(
    c550_hw: HardwareProfile,
    foreign_hw: HardwareProfile,
    default_ctx: ExecutionContext,
) -> None:
    caps_c550 = extract_hardware_capabilities(c550_hw)
    caps_foreign = extract_hardware_capabilities(foreign_hw)
    assert (caps_c550.wave_width, caps_c550.cu_count, caps_c550.max_shared_bytes_per_block) == (64, 104, 65536)
    assert (caps_foreign.wave_width, caps_foreign.cu_count, caps_foreign.max_shared_bytes_per_block) == (32, 132, 232448)

    # 1. Run all 7 standard pure-math workloads on BOTH hardware profiles!
    for tag, spec, bind in _build_seven_diverse_workloads():
        aw = analyze_workload(spec, binding=bind)
        res_c = lower_workload_to_plans(aw, c550_hw, default_ctx)
        res_f = lower_workload_to_plans(aw, foreign_hw, default_ctx)

        assert res_c.total_unique_legal > 0, f"{tag} failed on C550"
        assert res_f.total_unique_legal > 0, f"{tag} failed on foreign GPU"

        # Verify thread counts adapt cleanly to wave_width (64 vs 32)
        threads_c = {kp.grid.threads_per_cta for c in res_c.candidates for kp in c.plan.kernels}
        threads_f = {kp.grid.threads_per_cta for c in res_f.candidates for kp in c.plan.kernels}
        assert all(t % 64 == 0 for t in threads_c)
        assert all(t % 32 == 0 for t in threads_f)

        if tag == "dense_4096":
            # Foreign wave32 GPU explores 64-thread (2-wave32) and >64 KiB shared-memory configurations!
            assert 64 in threads_f
            assert 64 not in threads_c
            max_smem_c = max(
                kp.live_values.total_shared_bytes for c in res_c.candidates for kp in c.plan.kernels
            )
            max_smem_f = max(
                kp.live_values.total_shared_bytes for c in res_f.candidates for kp in c.plan.kernels
            )
            assert max_smem_c <= 65536
            assert 65536 < max_smem_f <= 232448

    # 2. Pure-math FP8_E4M3 contraction: REJECTED on C550 v1.1, LEGAL on foreign FP8 GPU!
    fp8_spec = WorkloadSpec(
        name="portable_fp8_contraction",
        axes=(Axis("m", 512), Axis("n", 512), Axis("k", 512)),
        tensors=(
            TensorView("A8", (512, 512), DType.FP8_E4M3, "input"),
            TensorView("B8", (512, 512), DType.FP8_E4M3, "input"),
            TensorView("Out32", (512, 512), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Out32",
                (ax("m"), ax("n")),
                Reduce(
                    "k",
                    "sum",
                    Unary("cast", Load("A8", (ax("m"), ax("k"))), DType.FP32)
                    * Unary("cast", Load("B8", (ax("n"), ax("k"))), DType.FP32),
                ),
                Domain(("m", "n")),
            ),
        ),
        numerics=NumericalContract.standard(DType.FP8_E4M3, DType.FP32),
    )
    aw_fp8 = analyze_workload(fp8_spec)

    res_fp8_c550 = lower_workload_to_plans(aw_fp8, c550_hw, default_ctx)
    assert res_fp8_c550.total_unique_legal == 0
    assert res_fp8_c550.total_rejected_illegal > 0
    assert any("Unsupported matrix instruction" in r for r in res_fp8_c550.rejected_reasons_sample)

    res_fp8_foreign = lower_workload_to_plans(aw_fp8, foreign_hw, default_ctx)
    assert res_fp8_foreign.total_unique_legal > 0
    assert res_fp8_foreign.total_rejected_illegal == 0
    # Foreign FP8 atom is 16x16x32 -> minimum tile_k is 32!
    assert min(c.strategy_params["region_0"]["tile_k"] for c in res_fp8_foreign.candidates) == 32
    sim_fp8_foreign = simulate(
        res_fp8_foreign.operator_spec,
        foreign_hw,
        default_ctx,
        candidate_plans=[c.plan for c in res_fp8_foreign.candidates[:4]],
    )
    assert sim_fp8_foreign.support_status == "supported"
    assert sim_fp8_foreign.T_hw_attainable_us is not None and sim_fp8_foreign.T_hw_attainable_us > 0.0
