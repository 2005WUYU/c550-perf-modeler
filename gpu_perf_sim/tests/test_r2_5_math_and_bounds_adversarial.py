"""Adversarial regression suite for R2.5-1 (Astra Forensic Audit P0-5 + Gate-2 Escape Closures).

Verifies permanent fixes across:
  1. `spec/interpreter.py`: Exact 64-bit integer truncating division, floor-division, and modulo near `2^60 + 7`.
  2. `analysis/semantics.py`:
     - (a) Predicate-order-invariant cardinality via fixed-point transitive closure & integer FM projection,
           plus conservative downgrade to `"bounded"` on non-unit integer dark-shadow systems;
     - (b) Lazy `Guard` compulsory read accounting (constant-false/true, domain-contradictory, affine-split, dynamic);
     - (c) Complete multi-axis contraction realization (`k_axes`, `all_reduction_axes`, `k_extent`, 576 MACs)
           and distinct bit-decoded operand domain counting (`decoded_operand_distinct_elements`);
     - (d) Online monoid strict indexed-read equivalence across `max`, `exp`, `sum_exp`, and payload reductions;
     - (e) Alias-aware compulsory footprint accounting via exact bit-interval union & write-before-read subtraction.
  3. `op_sim/bounds.py`:
     - (a) Complete removal of stealth `batch_size/num_q_heads/seq_len_q/seq_len_kv/head_dim` FLOP template;
     - (b) Strict separation of `matrix_flops`, `vector_fp_flops`, `sfu_ops`, and `int_alu_ops` in `L_ref_empirical`
           and rejection of heterogeneous AST op sums from strict certification;
     - (c) Removal of caller-controlled `op.params["exact_warm_address_proof"] = True` bypass.
  4. `tests/test_gate2_purity.py`:
     - Rejection of `if len(spec.body) == 4:` and all statement-list length template dispatchers.
"""

from __future__ import annotations

import copy
import importlib.util
import itertools
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

from gpu_perf_sim.analysis import Cardinality, analyze_domain, analyze_workload, compute_access_cardinality
from gpu_perf_sim.op_sim.bounds import (
    compute_empirical_reference,
    compute_strict_bounds,
    derive_compulsory_work,
)
from gpu_perf_sim.op_sim.profile import HardwareProfile, compile_profile
from gpu_perf_sim.op_sim.specs import (
    ExecutionContext,
    L2ResidentRegion,
    NumericalContract as OpNumericalContract,
    OperatorSpec,
    TensorSpec,
)
from gpu_perf_sim.spec import (
    AffinePredicate,
    Axis,
    Binary,
    BitEncoding,
    BitExtract,
    ConstInt,
    ConstVal,
    Domain,
    DType,
    Guard,
    IndexContract,
    IndexToValue,
    LetBinding,
    Load,
    NumericalContract,
    Reduce,
    SignExtend,
    StoreOutput,
    TensorView,
    Unary,
    ValueToIndex,
    Var,
    WorkloadSpec,
    ax,
    evaluate_workload,
    floordiv,
    indirect,
    mod,
)

_TESTS_DIR = Path(__file__).resolve().parent
_G2_SPEC = importlib.util.spec_from_file_location("_gate2_purity_adv", _TESTS_DIR / "test_gate2_purity.py")
assert _G2_SPEC is not None and _G2_SPEC.loader is not None
_G2_MOD = importlib.util.module_from_spec(_G2_SPEC)
_G2_SPEC.loader.exec_module(_G2_MOD)
scan_statement_count_dispatch = _G2_MOD.scan_statement_count_dispatch

_REG_SPEC = importlib.util.spec_from_file_location(
    "_bounds_reg_adv", _TESTS_DIR / "test_op_sim_bounds_predict_regression.py"
)
assert _REG_SPEC is not None and _REG_SPEC.loader is not None
_REG_MOD = importlib.util.module_from_spec(_REG_SPEC)
_REG_SPEC.loader.exec_module(_REG_MOD)
_make_documented_hw_profile = _REG_MOD._make_documented_hw_profile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HW_PROFILE_PATH = PROJECT_ROOT / "profiles" / "metax" / "c550_hw_profile_v1_1.json"


@pytest.fixture(scope="module")
def c550_hw() -> HardwareProfile:
    assert HW_PROFILE_PATH.is_file(), f"Missing HardwareProfile at {HW_PROFILE_PATH}"
    return HardwareProfile.from_json(HW_PROFILE_PATH.read_text(encoding="utf-8"))


# ===========================================================================
# 1. PREDICATE-ORDER INVARIANCE & TRANSITIVE CLOSURE / CONSERVATIVE BOUNDS
# ===========================================================================


def test_1_predicate_order_invariance_and_dark_shadow_conservative_downgrade() -> None:
    """Reproduce Astra Section 4.1 (`O[i,j,k] = A[i]` under `j <= k-2` and `i <= j`) in all predicate orders."""
    p_ij = AffinePredicate((("i", 1), ("j", -1)), 0)      # i <= j
    p_jk = AffinePredicate((("j", 1), ("k", -1)), -2)     # j <= k - 2

    for order_label, preds in (
        ("j_le_km2_then_i_le_j", (p_jk, p_ij)),
        ("i_le_j_then_j_le_km2", (p_ij, p_jk)),
    ):
        spec = WorkloadSpec(
            name=f"astra_pred_order_{order_label}",
            axes=(Axis("i", 8), Axis("j", 8), Axis("k", 8)),
            tensors=(
                TensorView("A", (8,), DType.FP32, "input"),
                TensorView("O", (8, 8, 8), DType.FP32, "output"),
            ),
            body=(
                StoreOutput(
                    "O",
                    (ax("i"), ax("j"), ax("k")),
                    Load("A", (ax("i"),)),
                    Domain(("i", "j", "k"), preds),
                ),
            ),
            numerics=NumericalContract(),
        )
        analyzed = analyze_workload(spec)
        read_a = next(a for a in analyzed.statements[0].accesses if a.tensor_name == "A")
        assert read_a.cardinality == Cardinality(6, 6, 6.0, "exact"), (
            f"Predicate order {order_label} produced {read_a.cardinality}"
        )
        assert read_a.distinct_elements == 6
        assert analyzed.compulsory_read_bits == 6 * 32
        assert analyzed.compulsory_read_bytes == 24.0

    # Large-domain analytic test (N = 100,000 -> N^3 = 10^15 >> 65536 enumeration cap) across all 3! = 6 permutations
    N = 100_000
    p1 = AffinePredicate((("i", 1), ("j", -1)), 0)     # i <= j
    p2 = AffinePredicate((("j", 1), ("k", -1)), -1)    # j <= k - 1
    p3 = AffinePredicate((("k", 1), ("m", -1)), -2)    # k <= m - 2  => i <= m - 3 <= 99,996 (99,997 elements)
    for perm in itertools.permutations((p1, p2, p3)):
        spec_large = WorkloadSpec(
            name="large_4axis_chain",
            axes=(Axis("i", N), Axis("j", N), Axis("k", N), Axis("m", N)),
            tensors=(
                TensorView("A", (N,), DType.FP32, "input"),
                TensorView("O", (N, 1), DType.FP32, "output"),
            ),
            body=(
                StoreOutput(
                    "O",
                    (ax("i"), ConstInt(0)),
                    Reduce(("j", "k", "m"), "sum", Load("A", (ax("i"),)), predicates=tuple(perm)),
                    Domain(("i",)),
                ),
            ),
            numerics=NumericalContract(),
        )
        an_large = analyze_workload(spec_large)
        rd_large = next(a for a in an_large.statements[0].accesses if a.tensor_name == "A")
        assert rd_large.cardinality == Cardinality(N - 3, N - 3, float(N - 3), "exact")

    # Negative-cycle infeasibility on large domain: i <= j, j <= k - 2, k <= i + 1 => i <= i - 1 => 0 points!
    p_cycle = AffinePredicate((("k", 1), ("i", -1)), 1)
    spec_empty = WorkloadSpec(
        name="negative_cycle_empty",
        axes=(Axis("i", N), Axis("j", N), Axis("k", N)),
        tensors=(
            TensorView("A", (N,), DType.FP32, "input"),
            TensorView("O", (N,), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "O",
                (ax("i"),),
                Reduce(("j", "k"), "sum", Load("A", (ax("i"),)), predicates=(p_jk, p_cycle, p_ij)),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    an_empty = analyze_workload(spec_empty)
    assert [a for a in an_empty.statements[0].accesses if a.tensor_name == "A"] == []
    assert an_empty.statements[0].reductions[0].active_points == 0
    assert an_empty.compulsory_read_bits == 0
    amap_empty = {a.name: a for a in spec_empty.axes}
    tmap_empty = {t.name: t for t in spec_empty.tensors}
    dom_empty = analyze_domain(Domain(("i", "j", "k"), (p_jk, p_cycle, p_ij)), amap_empty)
    assert dom_empty.cardinality == Cardinality.exact(0)
    assert (
        compute_access_cardinality(
            tmap_empty["A"],
            (ax("i"),),
            ("i", "j", "k"),
            (p_jk, p_cycle, p_ij),
            dom_empty,
            amap_empty,
            tmap_empty,
        )
        == Cardinality.exact(0)
    )

    # Non-unit integer parity dark-shadow system on large domain:
    #   3*i + 1 <= 2*j  (3*i - 2*j <= -1)  AND  2*j <= 3*i + 1  (2*j - 3*i <= 1)
    # Over R, j = (3*i + 1)/2 exists for all i in [0, 66665] (66,666 values),
    # whereas over Z, 3*i + 1 must be even (only odd i, 33,333 values!).
    # Must preserve conservative bounds enclosing 33,333 and downgrade proof to "bounded" (NEVER emit a wrong "exact"!).
    p_dark_1 = AffinePredicate((("i", 3), ("j", -2)), -1)
    p_dark_2 = AffinePredicate((("j", 2), ("i", -3)), 1)
    true_odd_i_count = sum(1 for i_val in range(N) if (3 * i_val + 1) % 2 == 0 and 0 <= (3 * i_val + 1) // 2 < N)
    assert true_odd_i_count == 33_333
    for preds_nu in ((p_dark_1, p_dark_2), (p_dark_2, p_dark_1)):
        spec_nu = WorkloadSpec(
            name="non_unit_parity_dark_shadow",
            axes=(Axis("i", N), Axis("j", N)),
            tensors=(
                TensorView("A", (N,), DType.FP32, "input"),
                TensorView("O", (N,), DType.FP32, "output"),
            ),
            body=(
                StoreOutput(
                    "O",
                    (ax("i"),),
                    Reduce("j", "sum", Load("A", (ax("i"),)), predicates=preds_nu),
                    Domain(("i",)),
                ),
            ),
            numerics=NumericalContract(),
        )
        an_nu = analyze_workload(spec_nu)
        rd_nu = next(a for a in an_nu.statements[0].accesses if a.tensor_name == "A")
        assert rd_nu.cardinality.proof == "bounded"
        assert rd_nu.cardinality.lower_bound <= true_odd_i_count <= rd_nu.cardinality.upper_bound


# ===========================================================================
# 2. LAZY GUARD COMPULSORY READ ACCOUNTING
# ===========================================================================


def test_2_lazy_guard_compulsory_read_accounting() -> None:
    """Verify `Guard(False, A[i], B[i])` never counts `A` as compulsory read, and dynamic guards downgrade proof."""
    # 1. Statically constant-false Guard
    spec_false = WorkloadSpec(
        name="guard_const_false",
        axes=(Axis("i", 8),),
        tensors=(
            TensorView("A", (8,), DType.FP32, "input"),
            TensorView("B", (8,), DType.FP32, "input"),
            TensorView("Out", (8,), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Out",
                (ax("i"),),
                Guard(ConstVal(False, DType.BOOL), Load("A", (ax("i"),)), Load("B", (ax("i"),))),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    an_false = analyze_workload(spec_false)
    acc_names_false = [a.tensor_name for a in an_false.statements[0].accesses if a.role == "read"]
    assert acc_names_false == ["B"]
    assert "A" not in an_false.statements[0].reads_bases
    assert an_false.compulsory_read_bytes == 8 * 4.0

    # Verify lazy interpreter execution does not even require "A" to be populated!
    b_vals = np.arange(8, dtype=np.float32) + 10.0
    out_false = evaluate_workload(spec_false, {"B": b_vals})["Out"]
    np.testing.assert_array_equal(out_false, b_vals)

    # 2. Statically constant-true Guard
    spec_true = WorkloadSpec(
        name="guard_const_true",
        axes=(Axis("i", 8),),
        tensors=spec_false.tensors,
        body=(
            StoreOutput(
                "Out",
                (ax("i"),),
                Guard(ConstVal(True, DType.BOOL), Load("A", (ax("i"),)), Load("B", (ax("i"),))),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    an_true = analyze_workload(spec_true)
    acc_names_true = [a.tensor_name for a in an_true.statements[0].accesses if a.role == "read"]
    assert acc_names_true == ["A"]
    assert "B" not in an_true.statements[0].reads_bases
    assert an_true.compulsory_read_bytes == 8 * 4.0

    # 3. Domain-contradictory Guard: i < 0 over i in [0, 8)
    cond_neg = Binary("lt", IndexToValue(ax("i"), DType.INT32), ConstVal(0, DType.INT32))
    spec_contradict = WorkloadSpec(
        name="guard_domain_contradictory",
        axes=(Axis("i", 8),),
        tensors=spec_false.tensors,
        body=(
            StoreOutput(
                "Out",
                (ax("i"),),
                Guard(cond_neg, Load("A", (ax("i"),)), Load("B", (ax("i"),))),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    an_contra = analyze_workload(spec_contradict)
    assert [a.tensor_name for a in an_contra.statements[0].accesses if a.role == "read"] == ["B"]
    assert an_contra.compulsory_read_bytes == 8 * 4.0

    # 4. Affine-split Guard: i < 3 takes A[i] (3 elems = 12 B), i >= 3 takes B[i] (5 elems = 20 B)
    cond_split = Binary("lt", IndexToValue(ax("i"), DType.INT32), ConstVal(3, DType.INT32))
    spec_split = WorkloadSpec(
        name="guard_affine_split",
        axes=(Axis("i", 8),),
        tensors=spec_false.tensors,
        body=(
            StoreOutput(
                "Out",
                (ax("i"),),
                Guard(cond_split, Load("A", (ax("i"),)), Load("B", (ax("i"),))),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    an_split = analyze_workload(spec_split)
    acc_split = {a.tensor_name: a for a in an_split.statements[0].accesses if a.role == "read"}
    assert acc_split["A"].cardinality == Cardinality.exact(3)
    assert acc_split["B"].cardinality == Cardinality.exact(5)
    assert an_split.compulsory_read_bytes == (3 + 5) * 4.0

    # 5. Dynamic data-dependent Guard: Mask[i] > 0 -> Mask is compulsory (32 B), A and B are non-compulsory bounded!
    cond_dyn = Binary("lt", ConstVal(0, DType.INT32), Load("Mask", (ax("i"),)))
    spec_dyn = WorkloadSpec(
        name="guard_dynamic",
        axes=(Axis("i", 8),),
        tensors=(
            TensorView("Mask", (8,), DType.INT32, "input"),
            TensorView("A", (8,), DType.FP32, "input"),
            TensorView("B", (8,), DType.FP32, "input"),
            TensorView("Out", (8,), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Out",
                (ax("i"),),
                Guard(cond_dyn, Load("A", (ax("i"),)), Load("B", (ax("i"),))),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    an_dyn = analyze_workload(spec_dyn)
    acc_dyn = {a.tensor_name: a for a in an_dyn.statements[0].accesses if a.role == "read"}
    assert acc_dyn["Mask"].is_compulsory is True
    assert acc_dyn["Mask"].cardinality == Cardinality.exact(8)
    assert acc_dyn["A"].is_compulsory is False
    assert acc_dyn["A"].cardinality == Cardinality(0, 8, 8.0, "bounded")
    assert acc_dyn["B"].is_compulsory is False
    assert acc_dyn["B"].cardinality == Cardinality(0, 8, 8.0, "bounded")
    assert an_dyn.compulsory_read_bytes == 8 * 4.0


# ===========================================================================
# 3. TWO-AXIS CONTRACTION COMPLETE REDUCTION REALIZATION & PACKED DECODE DOMAIN
# ===========================================================================


def test_3_two_axis_contraction_complete_reduction_axes_and_decoded_distinct_count() -> None:
    """Reproduce Astra Section 4.2 (`sum_{k=0..3} sum_{q=0..2} A[i,k] * B[k,q,j]`, 576 MACs) & Section 3.4."""
    expr_multi = Reduce(
        ("k", "q"),
        "sum",
        Load("A", (ax("i"), ax("k"))) * Load("B", (ax("k"), ax("q"), ax("j"))),
    )
    expr_nested = Reduce(
        "k",
        "sum",
        Reduce(
            "q",
            "sum",
            Load("A", (ax("i"), ax("k"))) * Load("B", (ax("k"), ax("q"), ax("j"))),
        ),
    )

    rng = np.random.default_rng(2026)
    a_np = rng.standard_normal((8, 4)).astype(np.float32)
    b_np = rng.standard_normal((4, 3, 6)).astype(np.float32)
    ref_out = np.einsum("ik,kqj->ij", a_np, b_np)

    for tag, red_expr in (("multi_axis_fold", expr_multi), ("nested_sum_folds", expr_nested)):
        spec = WorkloadSpec(
            name=f"two_axis_contraction_{tag}",
            axes=(Axis("i", 8), Axis("j", 6), Axis("k", 4), Axis("q", 3)),
            tensors=(
                TensorView("A", (8, 4), DType.FP32, "input"),
                TensorView("B", (4, 3, 6), DType.FP32, "input"),
                TensorView("O", (8, 6), DType.FP32, "output"),
            ),
            body=(StoreOutput("O", (ax("i"), ax("j")), red_expr, Domain(("i", "j"))),),
            numerics=NumericalContract(),
        )
        analyzed = analyze_workload(spec)
        assert len(analyzed.contractions) == 1, f"Expected 1 contraction for {tag}"
        c = analyzed.contractions[0]
        assert c.m_axes == ("i",)
        assert c.n_axes == ("j",)
        assert c.shared_k_axes == ("k",)
        assert c.extra_lhs_reduction_axes == ()
        assert c.extra_rhs_reduction_axes == ("q",)
        assert c.all_reduction_axes == ("k", "q")
        assert c.k_axes == ("k", "q")
        assert c.m_extent == 8
        assert c.n_extent == 6
        assert c.k_extent == 12
        assert c.batch_extent == 1
        assert c.m_extent * c.n_extent * c.k_extent == 576
        assert c.active_macs == Cardinality.exact(576)
        assert c.active_flops == 1152.0

        got = evaluate_workload(spec, {"A": a_np, "B": b_np})["O"]
        np.testing.assert_allclose(got, ref_out, rtol=1e-5, atol=1e-5)

    # Packed 4-bit contraction (M=64, N=1024, K=1024): 67,108,864 MACs vs 1,048,576 distinct decoded weights!
    enc4 = BitEncoding(DType.UINT32, DType.INT4, 4, signed=True, elements_per_word=8)
    w_dec = Unary(
        "cast",
        SignExtend(
            BitExtract(Load("WPacked", (ax("n"), floordiv(ax("k"), 8))), mod(ax("k"), 8) * 4, 4),
            4,
            DType.INT32,
        ),
        DType.FP16,
    ) * Load("WScale", (ax("n"), floordiv(ax("k"), 32)))

    spec_packed = WorkloadSpec(
        name="packed_4bit_64x1024x1024",
        axes=(Axis("m", 64), Axis("n", 1024), Axis("k", 1024)),
        tensors=(
            TensorView("Act", (64, 1024), DType.FP16, "input"),
            TensorView("WPacked", (1024, 128), DType.UINT32, "input", storage_encoding=enc4),
            TensorView("WScale", (1024, 32), DType.FP16, "input"),
            TensorView("Out", (64, 1024), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Out",
                (ax("m"), ax("n")),
                Reduce(
                    "k",
                    "sum",
                    Unary("cast", Load("Act", (ax("m"), ax("k"))), DType.FP32)
                    * Unary("cast", w_dec, DType.FP32),
                ),
                Domain(("m", "n")),
            ),
        ),
        numerics=NumericalContract.standard(DType.FP16, DType.FP32),
    )
    an_packed = analyze_workload(spec_packed)
    assert len(an_packed.contractions) == 1
    cp = an_packed.contractions[0]
    assert cp.has_bit_decoded_operand is True
    assert cp.active_macs == Cardinality.exact(64 * 1024 * 1024)
    assert cp.decoded_operand_distinct_elements == (("WPacked", 1024 * 1024),)


# ===========================================================================
# 4. ONLINE MONOID STRICT INDEXED-READ EQUIVALENCE
# ===========================================================================


def test_4_online_monoid_rejects_non_equivalent_indexed_reads() -> None:
    """Verify OnlineMonoidChain rejects variable-name matches that read transposed/shifted/different indices."""
    axes_base = (Axis("r", 8), Axis("c", 8), Axis("d", 4))
    tensors_base = (
        TensorView("S", (8, 8), DType.FP32, "input"),
        TensorView("S_alt", (8, 8), DType.FP32, "input"),
        TensorView("V", (8, 4), DType.FP32, "input"),
        TensorView("O", (8, 4), DType.FP32, "output"),
    )

    # Baseline valid chain (with explicit exp_binding `e_val`) -> LEGAL
    spec_valid = WorkloadSpec(
        name="online_valid_with_exp_let",
        axes=axes_base,
        tensors=tensors_base,
        body=(
            LetBinding("m_val", Domain(("r",)), Reduce("c", "max", Load("S", (ax("r"), ax("c"))))),
            LetBinding(
                "e_val",
                Domain(("r", "c")),
                Unary("exp", Load("S", (ax("r"), ax("c"))) - Var("m_val", (ax("r"),))),
            ),
            LetBinding("l_val", Domain(("r",)), Reduce("c", "sum", Var("e_val", (ax("r"), ax("c"))))),
            StoreOutput(
                "O",
                (ax("r"), ax("d")),
                Reduce(
                    "c",
                    "sum",
                    (Var("e_val", (ax("r"), ax("c"))) / Var("l_val", (ax("r"),)))
                    * Load("V", (ax("c"), ax("d"))),
                ),
                Domain(("r", "d")),
            ),
        ),
        numerics=NumericalContract(),
    )
    assert len(analyze_workload(spec_valid).legal_online_chains) == 1

    # Attack A (L2667-2679): `m_val[0]` constant index instead of `m_val[r]` in sum stage!
    spec_bad_max_idx = WorkloadSpec(
        name="online_bad_max_index",
        axes=axes_base,
        tensors=tensors_base,
        body=(
            LetBinding("m_val", Domain(("r",)), Reduce("c", "max", Load("S", (ax("r"), ax("c"))))),
            LetBinding(
                "l_val",
                Domain(("r",)),
                Reduce(
                    "c",
                    "sum",
                    Unary("exp", Load("S", (ax("r"), ax("c"))) - Var("m_val", (ConstInt(0),))),
                ),
            ),
            StoreOutput(
                "O",
                (ax("r"), ax("d")),
                Reduce(
                    "c",
                    "sum",
                    (
                        Unary("exp", Load("S", (ax("r"), ax("c"))) - Var("m_val", (ConstInt(0),)))
                        / Var("l_val", (ax("r"),))
                    )
                    * Load("V", (ax("c"), ax("d"))),
                ),
                Domain(("r", "d")),
            ),
        ),
        numerics=NumericalContract(),
    )
    assert len(analyze_workload(spec_bad_max_idx).legal_online_chains) == 0

    # Attack B (L2828): `e_val[c, r]` transposed read inside `l_val` Fold!
    spec_bad_exp_transpose = WorkloadSpec(
        name="online_bad_exp_transpose",
        axes=axes_base,
        tensors=tensors_base,
        body=(
            spec_valid.body[0],
            spec_valid.body[1],
            LetBinding("l_val", Domain(("r",)), Reduce("c", "sum", Var("e_val", (ax("c"), ax("r"))))),
            spec_valid.body[3],
        ),
        numerics=NumericalContract(),
    )
    an_bad_tr = analyze_workload(spec_bad_exp_transpose)
    assert len(an_bad_tr.legal_online_chains) == 0
    assert all(not ch.numerically_legal for ch in an_bad_tr.online_chains)

    # Attack C: payload Fold divides by `l_val[(r + 1) % 8]` (shifted row index) or reads `e_val[c, r]`!
    spec_bad_payload_idx = WorkloadSpec(
        name="online_bad_payload_index",
        axes=axes_base,
        tensors=tensors_base,
        body=(
            spec_valid.body[0],
            spec_valid.body[1],
            spec_valid.body[2],
            StoreOutput(
                "O",
                (ax("r"), ax("d")),
                Reduce(
                    "c",
                    "sum",
                    (Var("e_val", (ax("r"), ax("c"))) / Var("l_val", (mod(ax("r") + 1, 8),)))
                    * Load("V", (ax("c"), ax("d"))),
                ),
                Domain(("r", "d")),
            ),
        ),
        numerics=NumericalContract(),
    )
    assert len(analyze_workload(spec_bad_payload_idx).legal_online_chains) == 0

    # Attack D: payload Fold recomputes `exp(S_alt[r, c] - m_val[r]) / l_val[r]` on a DIFFERENT tensor `S_alt`!
    spec_bad_payload_tensor = WorkloadSpec(
        name="online_bad_payload_tensor",
        axes=axes_base,
        tensors=tensors_base,
        body=(
            spec_valid.body[0],
            LetBinding(
                "l_val",
                Domain(("r",)),
                Reduce("c", "sum", Unary("exp", Load("S", (ax("r"), ax("c"))) - Var("m_val", (ax("r"),)))),
            ),
            StoreOutput(
                "O",
                (ax("r"), ax("d")),
                Reduce(
                    "c",
                    "sum",
                    (
                        Unary("exp", Load("S_alt", (ax("r"), ax("c"))) - Var("m_val", (ax("r"),)))
                        / Var("l_val", (ax("r"),))
                    )
                    * Load("V", (ax("c"), ax("d"))),
                ),
                Domain(("r", "d")),
            ),
        ),
        numerics=NumericalContract(),
    )
    assert len(analyze_workload(spec_bad_payload_tensor).legal_online_chains) == 0


# ===========================================================================
# 5. DISJOINT & OVERLAPPING TENSORVIEW ALIAS FOOTPRINT ACCOUNTING
# ===========================================================================


def test_5_alias_aware_interval_union_compulsory_footprint() -> None:
    """Verify exact bit-interval union and write-before-read subtraction across aliased `TensorView`s."""
    # Case 1: Partially overlapping input views on `SharedBuf`:
    #   ViewA: [0, 512) bits (16 x FP32 = 64 B), ViewB: [256, 768) bits (16 x FP32 = 64 B)
    #   Exact union = [0, 768) bits = 96.0 B (NOT 64 + 64 = 128 B!)
    spec_overlap = WorkloadSpec(
        name="alias_overlapping_inputs",
        axes=(Axis("i", 16),),
        tensors=(
            TensorView("ViewA", (16,), DType.FP32, "input", base="SharedBuf", origin_bits=0),
            TensorView("ViewB", (16,), DType.FP32, "input", base="SharedBuf", origin_bits=256),
            TensorView("Out", (16,), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Out",
                (ax("i"),),
                Load("ViewA", (ax("i"),)) + Load("ViewB", (ax("i"),)),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    an_overlap = analyze_workload(spec_overlap)
    assert an_overlap.compulsory_read_bits == 768
    assert an_overlap.compulsory_read_bytes == 96.0

    # Case 2: Disjoint slices from the SAME `origin_bits=0` view:
    #   Slice 0 reads [0, 256) bits (8 x FP32 = 32 B); Slice 1 reads [512, 768) bits (8 x FP32 = 32 B)
    #   Exact union = 512 bits = 64.0 B (NOT max(32, 32) = 32 B!)
    spec_same_origin_disjoint = WorkloadSpec(
        name="alias_same_origin_disjoint_slices",
        axes=(Axis("i", 8),),
        tensors=(
            TensorView("Buf", (24,), DType.FP32, "input", base="SharedBuf", origin_bits=0),
            TensorView("Out", (8,), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Out",
                (ax("i"),),
                Load("Buf", (ax("i"),)) + Load("Buf", (ax("i") + 16,)),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    an_disjoint = analyze_workload(spec_same_origin_disjoint)
    assert an_disjoint.compulsory_read_bits == 512
    assert an_disjoint.compulsory_read_bytes == 64.0

    # Case 3: Disjoint write-then-read views sharing `base="Workspace"`:
    #   Stmt 0 writes `LeftHalf` [0, 256) bits (32 B); Stmt 1 reads `RightHalf` [256, 512) bits (32 B).
    #   Writing `LeftHalf` MUST NOT suppress compulsory cold read of disjoint `RightHalf`!
    spec_write_then_disjoint_read = WorkloadSpec(
        name="alias_write_then_disjoint_read",
        axes=(Axis("i", 8),),
        tensors=(
            TensorView("LeftHalf", (8,), DType.FP32, "inout", base="Workspace", origin_bits=0),
            TensorView("RightHalf", (8,), DType.FP32, "inout", base="Workspace", origin_bits=256),
            TensorView("FinalOut", (8,), DType.FP32, "output"),
        ),
        body=(
            StoreOutput("LeftHalf", (ax("i"),), ConstVal(1.0, DType.FP32), Domain(("i",))),
            StoreOutput("FinalOut", (ax("i"),), Load("RightHalf", (ax("i"),)), Domain(("i",))),
        ),
        numerics=NumericalContract(),
    )
    an_w_disj = analyze_workload(spec_write_then_disjoint_read)
    assert an_w_disj.compulsory_read_bits == 256
    assert an_w_disj.compulsory_read_bytes == 32.0
    assert an_w_disj.compulsory_write_bits == 256 + 256

    # Case 4: Partially overlapping write-then-read on `base="Workspace"`:
    #   Stmt 0 writes [0, 256) bits; Stmt 1 reads [128, 384) bits -> unwritten cold suffix is [256, 384) = 128 bits!
    spec_write_then_partial_read = WorkloadSpec(
        name="alias_write_then_partial_read",
        axes=(Axis("i", 8),),
        tensors=(
            TensorView("WriteView", (8,), DType.FP32, "inout", base="Workspace", origin_bits=0),
            TensorView("ReadView", (8,), DType.FP32, "inout", base="Workspace", origin_bits=128),
            TensorView("FinalOut", (8,), DType.FP32, "output"),
        ),
        body=(
            StoreOutput("WriteView", (ax("i"),), ConstVal(2.0, DType.FP32), Domain(("i",))),
            StoreOutput("FinalOut", (ax("i"),), Load("ReadView", (ax("i"),)), Domain(("i",))),
        ),
        numerics=NumericalContract(),
    )
    an_w_part = analyze_workload(spec_write_then_partial_read)
    assert an_w_part.compulsory_read_bits == 128
    assert an_w_part.compulsory_read_bytes == 16.0


# ===========================================================================
# 6. INT64 / UINT64 EXACT DIVISION, FLOOR-DIV, AND MODULO NEAR 2^60 + 7
# ===========================================================================


def test_6_int64_exact_division_floordiv_and_mod_near_2_pow_60() -> None:
    """Verify ZERO float64 precision loss in `spec/interpreter.py` for INT64 values near `2^53..2^62`."""
    test_pairs: List[Tuple[int, int]] = [
        ((1 << 60) + 7, 3),
        ((1 << 60) + 7, -3),
        (-((1 << 60) + 7), 3),
        (-((1 << 60) + 7), -3),
        ((1 << 61) + 13, 7),
        (-((1 << 61) + 13), 7),
        ((1 << 62) - 5, 11),
        ((1 << 59) + 1, 3),
    ]
    n_cases = len(test_pairs)
    a_arr = np.array([p[0] for p in test_pairs], dtype=np.int64)
    b_arr = np.array([p[1] for p in test_pairs], dtype=np.int64)

    # Confirm float64 division WOULD have corrupted ((1 << 60) + 7) / 3 by 23!
    corrupted_f64 = int(math.trunc(((1 << 60) + 7) / 3))
    exact_py = ((1 << 60) + 7) // 3
    assert corrupted_f64 != exact_py

    a_load = Load("A", (ax("i"),))
    b_load = Load("B", (ax("i"),))
    trunc_q = Binary("div", a_load, b_load)
    trunc_r = Binary("sub", a_load, Binary("mul", trunc_q, b_load))

    # Also test FloorDivIndex & ModIndex on positive 60-bit indices via ValueToIndex -> IndexToValue
    pos_a_idx = ValueToIndex(Load("PosA", (ax("i"),)))
    floor_q3 = IndexToValue(floordiv(pos_a_idx, 3), DType.INT64)
    floor_m3 = IndexToValue(mod(pos_a_idx, 3), DType.INT64)

    spec = WorkloadSpec(
        name="int64_exact_div_mod",
        axes=(Axis("i", n_cases),),
        tensors=(
            TensorView("A", (n_cases,), DType.INT64, "input"),
            TensorView("B", (n_cases,), DType.INT64, "input"),
            TensorView("PosA", (n_cases,), DType.INT64, "input"),
            TensorView("TruncQ", (n_cases,), DType.INT64, "output"),
            TensorView("TruncR", (n_cases,), DType.INT64, "output"),
            TensorView("FloorQ3", (n_cases,), DType.INT64, "output"),
            TensorView("FloorM3", (n_cases,), DType.INT64, "output"),
        ),
        body=(
            StoreOutput("TruncQ", (ax("i"),), trunc_q, Domain(("i",))),
            StoreOutput("TruncR", (ax("i"),), trunc_r, Domain(("i",))),
            StoreOutput("FloorQ3", (ax("i"),), floor_q3, Domain(("i",))),
            StoreOutput("FloorM3", (ax("i"),), floor_m3, Domain(("i",))),
        ),
        numerics=NumericalContract(accum_dtype=DType.INT64),
    )

    pos_a_arr = np.abs(a_arr).astype(np.int64)
    outs = evaluate_workload(spec, {"A": a_arr, "B": b_arr, "PosA": pos_a_arr})

    for idx, (av, bv) in enumerate(test_pairs):
        q_abs = abs(av) // abs(bv)
        exp_tq = -q_abs if ((av < 0) ^ (bv < 0)) else q_abs
        exp_tr = av - exp_tq * bv
        assert int(outs["TruncQ"][idx]) == exp_tq, f"Case {idx}: got {outs['TruncQ'][idx]} != {exp_tq}"
        assert int(outs["TruncR"][idx]) == exp_tr, f"Case {idx}: got {outs['TruncR'][idx]} != {exp_tr}"

        pav = abs(av)
        assert int(outs["FloorQ3"][idx]) == (pav // 3)
        assert int(outs["FloorM3"][idx]) == (pav % 3)


# ===========================================================================
# 7. BOUNDS.PY TEMPLATE DELETION, RESOURCE-CLASS SEPARATION, WARM SPOOF & GATE-2
# ===========================================================================


def test_7_bounds_no_template_resource_separation_warm_spoof_and_gate2_body_len(
    c550_hw: HardwareProfile,
) -> None:
    """Verify `bounds.py` P0-5 fixes and Gate-2 `len(spec.body) == 4` rejection."""
    compiled = compile_profile(c550_hw)
    doc_hw = _make_documented_hw_profile(c550_hw)
    ctx_cold = ExecutionContext("ctx_cold", timing_mode="stream_amortized", cache_protocol="rotate_all")

    # 7a. Stealth `batch_size/num_q_heads/seq_len_q/seq_len_kv/head_dim` template is DELETED!
    op_stealth_params = OperatorSpec(
        operator_id="legacy_shaped_params_no_template",
        family="generic",
        tensors=(
            TensorSpec("Q", (2, 8, 128, 64), "bf16", is_input=True, is_output=False),
            TensorSpec("K", (2, 8, 128, 64), "bf16", is_input=True, is_output=False),
            TensorSpec("V", (2, 8, 128, 64), "bf16", is_input=True, is_output=False),
            TensorSpec("O", (2, 8, 128, 64), "bf16", is_input=False, is_output=True),
        ),
        params={
            "batch_size": 2,
            "num_q_heads": 8,
            "seq_len_q": 128,
            "seq_len_kv": 128,
            "head_dim": 64,
            "is_causal": True,
        },
        numerical_contract=OpNumericalContract("bf16", "fp32", "bf16"),
    )
    cw_no_tmpl = derive_compulsory_work(op_stealth_params, ctx_cold)
    assert cw_no_tmpl["flops_basis"] == "minimal_output_element_floor"
    assert cw_no_tmpl["compulsory_flops"] == 2 * 8 * 128 * 64
    assert cw_no_tmpl["flops_strict_certified"] is False
    assert cw_no_tmpl["read_strict_certified"] is False

    # 7b. Packed 4-bit contraction separates `matrix_flops` vs `vector_fp_flops` vs `int_alu_ops`!
    enc4 = BitEncoding(DType.UINT32, DType.INT4, 4, signed=True, elements_per_word=8)
    w_dec = Unary(
        "cast",
        SignExtend(
            BitExtract(Load("WPacked", (ax("n"), floordiv(ax("k"), 8))), mod(ax("k"), 8) * 4, 4),
            4,
            DType.INT32,
        ),
        DType.FP16,
    ) * Load("WScale", (ax("n"), floordiv(ax("k"), 32)))
    wspec_packed = WorkloadSpec(
        name="packed_4bit_64x1024x1024",
        axes=(Axis("m", 64), Axis("n", 1024), Axis("k", 1024)),
        tensors=(
            TensorView("Act", (64, 1024), DType.FP16, "input"),
            TensorView("WPacked", (1024, 128), DType.UINT32, "input", storage_encoding=enc4),
            TensorView("WScale", (1024, 32), DType.FP16, "input"),
            TensorView("Out", (64, 1024), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Out",
                (ax("m"), ax("n")),
                Reduce(
                    "k",
                    "sum",
                    Unary("cast", Load("Act", (ax("m"), ax("k"))), DType.FP32)
                    * Unary("cast", w_dec, DType.FP32),
                ),
                Domain(("m", "n")),
            ),
        ),
        numerics=NumericalContract.standard(DType.FP16, DType.FP32),
    )
    an_packed = analyze_workload(wspec_packed)
    op_packed = OperatorSpec(
        operator_id="packed_4bit_op",
        family="generic",
        tensors=(
            TensorSpec("Act", (64, 1024), "fp16", is_input=True, is_output=False),
            TensorSpec("WPacked", (1024, 128), "uint32", is_input=True, is_output=False),
            TensorSpec("WScale", (1024, 32), "fp16", is_input=True, is_output=False),
            TensorSpec("Out", (64, 1024), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=OpNumericalContract("fp16", "fp32", "fp32"),
    )
    cw_packed = derive_compulsory_work(op_packed, ctx_cold, analyzed=an_packed)
    # Compulsory contraction FLOPs MUST be strictly 2*64*1024*1024 = 134,217,728 (NOT 469,762,048!)
    # and decode work MUST use hoisted projected domain |pi_{n,k}(D)| = 1,048,576 (excluding index_alu!)
    assert cw_packed["matrix_flops"] == 134_217_728
    assert cw_packed["compulsory_flops"] == 134_217_728
    assert cw_packed["vector_fp_flops"] == 1_048_576
    assert cw_packed["int_unpack_ops"] == 2_097_152
    assert cw_packed["int_alu_ops"] == 2_097_152
    assert cw_packed["conversion_ops"] == 1_048_576

    emp_packed = compute_empirical_reference(op_packed, compiled, ctx_cold, analyzed=an_packed)
    terms_by_id = {t.term_id: t for t in emp_packed["terms"]}
    assert "empirical_sustained_matrix_compute" in terms_by_id
    assert "empirical_sustained_vector_fp_compute" in terms_by_id
    assert "empirical_sustained_int_alu_compute" in terms_by_id
    assert "empirical_sustained_conversion_compute_omitted" in terms_by_id

    mat_term = terms_by_id["empirical_sustained_matrix_compute"]
    vec_term = terms_by_id["empirical_sustained_vector_fp_compute"]
    int_term = terms_by_id["empirical_sustained_int_alu_compute"]
    assert mat_term.numerator_work == 134_217_728.0
    assert "matrix:" in mat_term.notes
    assert "simt:" in vec_term.notes
    assert "int_alu:int32_bit_unpack" in int_term.notes
    # INT32 bit-unpack sustained rate (~3.07 TOPS) is strictly separate from matrix (~296.5 TFLOPS) and int32_mul (~9.4 TOPS)
    assert int_term.capacity_rate is not None and mat_term.capacity_rate is not None
    assert int_term.capacity_rate == pytest.approx(3.0685259, rel=1e-6)
    assert int_term.capacity_rate < 0.1 * mat_term.capacity_rate
    assert emp_packed["L_ref_empirical_us"] < 5.0
    assert emp_packed["L_ref_empirical_us"] == pytest.approx(
        max(t.value_us for t in emp_packed["terms"]), rel=1e-12
    )

    # Confirm dense 4096^3 BF16 empirical reference preserves its valid 463.483 us matrix plateau!
    wspec_4096 = WorkloadSpec(
        name="dense_4096_bf16_check",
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
    an_4096 = analyze_workload(wspec_4096)
    op_4096 = OperatorSpec(
        operator_id="dense_4096_bf16_op",
        family="generic",
        tensors=(
            TensorSpec("A", (4096, 4096), "bf16", is_input=True, is_output=False),
            TensorSpec("B", (4096, 4096), "bf16", is_input=True, is_output=False),
            TensorSpec("C", (4096, 4096), "bf16", is_input=False, is_output=True),
        ),
        numerical_contract=OpNumericalContract("bf16", "fp32", "bf16"),
    )
    emp_4096 = compute_empirical_reference(op_4096, compiled, ctx_cold, analyzed=an_4096)
    assert emp_4096["dominant_term_id"] == "empirical_sustained_matrix_compute"
    assert emp_4096["L_ref_empirical_us"] == pytest.approx(463.483, abs=0.05)

    # Confirm heterogeneous non-contraction AST op sum (`index_alu + mul + exp`) is NOT marked strict-certified!
    wspec_hetero = WorkloadSpec(
        name="hetero_non_contraction",
        axes=(Axis("i", 1024),),
        tensors=(
            TensorView("X", (1024,), DType.FP32, "input"),
            TensorView("Y", (1024,), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Y",
                (ax("i"),),
                Unary("exp", Load("X", (floordiv(ax("i"), 4) * 4 + mod(ax("i"), 4),)) * ConstVal(0.5, DType.FP32)),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    an_hetero = analyze_workload(wspec_hetero)
    op_hetero = OperatorSpec(
        operator_id="hetero_op",
        family="generic",
        tensors=(
            TensorSpec("X", (1024,), "fp32", is_input=True, is_output=False),
            TensorSpec("Y", (1024,), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=OpNumericalContract("fp32", "fp32", "fp32"),
    )
    cw_hetero = derive_compulsory_work(op_hetero, ctx_cold, analyzed=an_hetero)
    assert cw_hetero["vector_fp_flops"] == 1024
    assert cw_hetero["sfu_ops"] == 1024
    # Schedule-dependent `index_alu` is excluded from compulsory ALU lower bounds in `bounds.py`!
    assert an_hetero.total_logical_op_counts.get("index_alu", 0.0) > 0.0
    assert cw_hetero["int_alu_ops"] == 0
    assert cw_hetero["flops_strict_certified"] is False
    cert_hetero = compute_strict_bounds(op_hetero, doc_hw, ctx_cold, analyzed=an_hetero)
    comp_term_hetero = next(t for t in cert_hetero.terms if t.resource == "compute")
    assert comp_term_hetero.is_strict_certified is False

    # 7c. Caller-controlled `op.params["exact_warm_address_proof"] = True` spoof is IGNORED!
    mib = 1024 * 1024
    op_warm_spoof = OperatorSpec(
        operator_id="spoofed_warm_proof_op",
        family="contraction",
        tensors=(
            TensorSpec("A", (1024, 1024), "fp32", is_input=True, is_output=False),   # 4 MiB
            TensorSpec("B", (1024, 1024), "fp32", is_input=True, is_output=False),   # 4 MiB
            TensorSpec("C", (1024, 1024), "fp32", is_input=False, is_output=True),   # 4 MiB
        ),
        params={"M": 1024, "N": 1024, "K": 1024, "exact_warm_address_proof": True},
        numerical_contract=OpNumericalContract("fp32", "fp32", "fp32"),
    )
    ctx_warm_anon = ExecutionContext(
        "ctx_warm_anon",
        timing_mode="stream_amortized",
        cache_protocol="stage2_carried",
        input_l2_warm_bytes={"A": 2 * mib},
    )
    cw_spoof = derive_compulsory_work(op_warm_spoof, ctx_warm_anon, l2_capacity_bytes=compiled.l2_capacity_bytes)
    assert cw_spoof["read_strict_certified"] is False
    assert cw_spoof["warm_certification_status"] == "adjusted_invalidated_without_exact_address_proof"
    cert_spoof = compute_strict_bounds(op_warm_spoof, doc_hw, ctx_warm_anon)
    hbm_spoof = next(t for t in cert_spoof.terms if t.resource == "hbm_memory")
    assert hbm_spoof.is_strict_certified is False

    # Whereas verified structural `L2ResidentRegion` byte-interval proof succeeds without touching `op.params`
    op_clean = copy.deepcopy(op_warm_spoof)
    op_clean.params.pop("exact_warm_address_proof", None)
    verified_reg = L2ResidentRegion(
        allocation_id="A",
        version=0,
        cache_domain_id="device_l2",
        region_desc={"start_byte": 0, "end_byte": 2 * mib},
        resident_bytes=2 * mib,
        survival_status="certified_surviving",
    )
    cw_struct = derive_compulsory_work(
        op_clean,
        ctx_warm_anon,
        l2_capacity_bytes=compiled.l2_capacity_bytes,
        warm_resident_regions=(verified_reg,),
    )
    assert cw_struct["read_strict_certified"] is True
    assert cw_struct["warm_certification_status"] == "adjusted_with_exact_address_proof"

    # 7d. Gate-2 scanner catches `if len(spec.body) == 4:` escape route with 100% certainty!
    escape_src = (
        "def dispatch(spec: object) -> str:\n"
        "    if len(spec.body) == 4:\n"
        "        return 'special'\n"
        "    return 'generic'\n"
    )
    viols = scan_statement_count_dispatch(escape_src, "stealth_dispatch.py")
    assert len(viols) == 1
    assert "statement-count" in viols[0]


# ===========================================================================
# 8. ASTRA R2.5 RE-AUDIT SECTION 1.5 COUNTEREXAMPLE 1: OVERLAPPING SPARSE SETS
# ===========================================================================


def test_8_astra_r25b_overlapping_sparse_address_sets_and_unproven_downgrade(
    c550_hw: HardwareProfile,
) -> None:
    """Reproduce Astra Section 1.5 (`Y[i] = A[2*i] + A[2*i + 2]`, `i=0..99999`, FP32 -> 400,004 B) & unproven downgrade."""
    doc_hw = _make_documented_hw_profile(c550_hw)
    ctx_cold = ExecutionContext("ctx_cold", timing_mode="stream_amortized", cache_protocol="rotate_all")

    # 8a. Astra exact counterexample: Y[i] = A[2*i] + A[2*i + 2], 0 <= i < 100000 (FP32)
    #     {0, 2, ..., 199998} U {2, 4, ..., 200000} = {0, 2, ..., 200000} -> 100,001 elements = 400,004 bytes!
    n_pts = 100_000
    spec_congruent = WorkloadSpec(
        name="astra_sparse_congruent_2i_and_2ip2",
        axes=(Axis("i", n_pts),),
        tensors=(
            TensorView("A", (2 * n_pts + 2,), DType.FP32, "input"),
            TensorView("Y", (n_pts,), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Y",
                (ax("i"),),
                Load("A", (ax("i") * 2,)) + Load("A", (ax("i") * 2 + 2,)),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    an_cong = analyze_workload(spec_congruent)
    assert an_cong.compulsory_read_bits == 100_001 * 32
    assert an_cong.compulsory_read_bytes == 400_004.0
    assert an_cong.compulsory_read_exact is True
    assert an_cong.compulsory_read_upper_bits == 100_001 * 32

    op_cong = OperatorSpec(
        operator_id="astra_sparse_congruent_op",
        family="generic",
        tensors=(
            TensorSpec("A", (2 * n_pts + 2,), "fp32", is_input=True, is_output=False),
            TensorSpec("Y", (n_pts,), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=OpNumericalContract("fp32", "fp32", "fp32"),
    )
    cw_cong = derive_compulsory_work(op_cong, ctx_cold, analyzed=an_cong)
    assert cw_cong["compulsory_read_bytes"] == 400_004
    assert cw_cong["read_strict_certified"] is True

    # 8b. Disjoint residues mod step: Y[i] = A[2*i] + A[2*i + 1], 0 <= i < 100000 -> exact 200,000 elems = 800,000 B!
    spec_even_odd = WorkloadSpec(
        name="sparse_disjoint_even_odd",
        axes=(Axis("i", n_pts),),
        tensors=(
            TensorView("A", (2 * n_pts,), DType.FP32, "input"),
            TensorView("Y", (n_pts,), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Y",
                (ax("i"),),
                Load("A", (ax("i") * 2,)) + Load("A", (ax("i") * 2 + 1,)),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    an_eo = analyze_workload(spec_even_odd)
    assert an_eo.compulsory_read_bytes == 800_000.0
    assert an_eo.compulsory_read_exact is True

    # 8c. Gapped congruent progressions: Y[i] = A[2*i] + A[2*i + 300000] -> exact 200,000 elems = 800,000 B (gap NOT filled!)
    spec_gapped = WorkloadSpec(
        name="sparse_gapped_congruent",
        axes=(Axis("i", n_pts),),
        tensors=(
            TensorView("A", (500_002,), DType.FP32, "input"),
            TensorView("Y", (n_pts,), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Y",
                (ax("i"),),
                Load("A", (ax("i") * 2,)) + Load("A", (ax("i") * 2 + 300_000,)),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    an_gap = analyze_workload(spec_gapped)
    assert an_gap.compulsory_read_bytes == 800_000.0
    assert an_gap.compulsory_read_exact is True

    # 8d. Unproven overlapping multi-access (different steps 2*i vs 3*i on A):
    #     True distinct count = |{2i} U {3i}| = 100,000 + 100,000 - 33,334 = 166,666 elems = 666,664 B.
    #     Without exact multi-step inclusion-exclusion proof, must emit conservative lower bound max(400000, 400000) = 400,000 B,
    #     upper bound 800,000 B, `compulsory_read_exact = False`, and `bounds.py` MUST downgrade `read_strict_certified = False`!
    spec_2i_3i = WorkloadSpec(
        name="sparse_unproven_2i_and_3i",
        axes=(Axis("i", n_pts),),
        tensors=(
            TensorView("A", (3 * n_pts,), DType.FP32, "input"),
            TensorView("Y", (n_pts,), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Y",
                (ax("i"),),
                Load("A", (ax("i") * 2,)) + Load("A", (ax("i") * 3,)),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    an_2i_3i = analyze_workload(spec_2i_3i)
    assert an_2i_3i.compulsory_read_exact is False
    assert an_2i_3i.compulsory_read_bytes == 400_000.0
    assert an_2i_3i.compulsory_read_upper_bits == 800_000 * 8
    assert an_2i_3i.compulsory_read_bytes <= 166_666 * 4.0 <= (an_2i_3i.compulsory_read_upper_bits / 8.0)

    op_2i_3i = OperatorSpec(
        operator_id="sparse_unproven_2i_3i_op",
        family="generic",
        tensors=(
            TensorSpec("A", (3 * n_pts,), "fp32", is_input=True, is_output=False),
            TensorSpec("Y", (n_pts,), "fp32", is_input=False, is_output=True),
        ),
        numerical_contract=OpNumericalContract("fp32", "fp32", "fp32"),
    )
    cw_2i_3i = derive_compulsory_work(op_2i_3i, ctx_cold, analyzed=an_2i_3i)
    assert cw_2i_3i["compulsory_read_bytes"] == 400_000
    assert cw_2i_3i["read_strict_certified"] is False
    cert_2i_3i = compute_strict_bounds(op_2i_3i, doc_hw, ctx_cold, analyzed=an_2i_3i)
    hbm_2i_3i = next(t for t in cert_2i_3i.terms if t.resource == "hbm_memory")
    assert hbm_2i_3i.is_strict_certified is False

    # 8e. Two individually exact unique-gather reads targeting the same 150,000-element table `A`:
    #     Each read accesses exactly 100,000 unique elements, but their overlap is unknown:
    #     lower bound on A = 400,000 B, upper bound on A = min(150,000, 200,000) * 4 = 600,000 B (+ two 400,000 B index tables)!
    uniq_ic = IndexContract(lower_bound=0, upper_bound=149_999, unique=True)
    spec_two_uniq_gathers = WorkloadSpec(
        name="two_unique_gathers_same_table",
        axes=(Axis("i", n_pts),),
        tensors=(
            TensorView("A", (150_000,), DType.FP32, "input"),
            TensorView("Perm1", (n_pts,), DType.INT32, "input", index_contract=uniq_ic),
            TensorView("Perm2", (n_pts,), DType.INT32, "input", index_contract=uniq_ic),
            TensorView("Y", (n_pts,), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Y",
                (ax("i"),),
                Load("A", (indirect("Perm1", ax("i")),)) + Load("A", (indirect("Perm2", ax("i")),)),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    an_g2 = analyze_workload(spec_two_uniq_gathers)
    assert an_g2.compulsory_read_exact is False
    # Lower: 400,000 (A) + 400,000 (Perm1) + 400,000 (Perm2) = 1,200,000 B
    # Upper: 600,000 (A, capped at 150,000 elems!) + 400,000 + 400,000 = 1,400,000 B
    assert an_g2.compulsory_read_bytes == 1_200_000.0
    assert an_g2.compulsory_read_upper_bits == 1_400_000 * 8


# ===========================================================================
# 9. ASTRA R2.5 RE-AUDIT SECTION 1.5 COUNTEREXAMPLE 2: TYPED CONSTANT GUARD
# ===========================================================================


def test_9_astra_r25b_typed_constant_folding_for_guard() -> None:
    """Reproduce Astra Section 1.5 FP32 `(2^24 + 1) == 2^24` Guard folding and verify 100% interpreter parity."""
    a_vals = np.arange(8, dtype=np.float32) + 100.0
    b_vals = np.arange(8, dtype=np.float32) + 200.0

    # 9a. Astra exact counterexample: in IEEE-754 FP32, (2^24 + 1.0) rounds to 2^24 -> condition is True -> keeps A, prunes B!
    cond_fp32 = Binary(
        "eq",
        Binary("add", ConstVal(float(1 << 24), DType.FP32), ConstVal(1.0, DType.FP32)),
        ConstVal(float(1 << 24), DType.FP32),
    )
    spec_fp32 = WorkloadSpec(
        name="astra_fp32_guard_2pow24_plus_1",
        axes=(Axis("i", 8),),
        tensors=(
            TensorView("A", (8,), DType.FP32, "input"),
            TensorView("B", (8,), DType.FP32, "input"),
            TensorView("Out", (8,), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Out",
                (ax("i"),),
                Guard(cond_fp32, Load("A", (ax("i"),)), Load("B", (ax("i"),))),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    an_fp32 = analyze_workload(spec_fp32)
    assert [a.tensor_name for a in an_fp32.statements[0].accesses if a.role == "read"] == ["A"]
    assert "B" not in an_fp32.statements[0].reads_bases
    assert an_fp32.compulsory_read_bytes == 32.0
    assert an_fp32.compulsory_read_exact is True
    # Interpreter lazy evaluation must succeed with ONLY "A" supplied (confirming "B" is dead!)
    out_fp32 = evaluate_workload(spec_fp32, {"A": a_vals})["Out"]
    np.testing.assert_array_equal(out_fp32, a_vals)

    # 9b. Contrast with FP64: in IEEE-754 FP64, (2^24 + 1.0) != 2^24 -> condition is False -> keeps B, prunes A!
    cond_fp64 = Binary(
        "eq",
        Binary("add", ConstVal(float(1 << 24), DType.FP64), ConstVal(1.0, DType.FP64)),
        ConstVal(float(1 << 24), DType.FP64),
    )
    spec_fp64 = WorkloadSpec(
        name="fp64_guard_2pow24_plus_1",
        axes=(Axis("i", 8),),
        tensors=spec_fp32.tensors,
        body=(
            StoreOutput(
                "Out",
                (ax("i"),),
                Guard(cond_fp64, Load("A", (ax("i"),)), Load("B", (ax("i"),))),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    an_fp64 = analyze_workload(spec_fp64)
    assert [a.tensor_name for a in an_fp64.statements[0].accesses if a.role == "read"] == ["B"]
    out_fp64 = evaluate_workload(spec_fp64, {"B": b_vals})["Out"]
    np.testing.assert_array_equal(out_fp64, b_vals)

    # 9c. FP16 (2^11 + 1 == 2^11 -> True), BF16 RNE (2^8 + 1 == 2^8 -> True), INT32 wraparound (2^31 - 1 + 1 == -2^31 -> True)
    for tag, cond_typed in (
        (
            "fp16_rne",
            Binary(
                "eq",
                Binary("add", ConstVal(2048.0, DType.FP16), ConstVal(1.0, DType.FP16)),
                ConstVal(2048.0, DType.FP16),
            ),
        ),
        (
            "bf16_rne",
            Binary(
                "eq",
                Binary("add", ConstVal(256.0, DType.BF16), ConstVal(1.0, DType.BF16)),
                ConstVal(256.0, DType.BF16),
            ),
        ),
        (
            "int32_wrap",
            Binary(
                "eq",
                Binary("add", ConstVal(2147483647, DType.INT32), ConstVal(1, DType.INT32)),
                ConstVal(-2147483648, DType.INT32),
            ),
        ),
    ):
        spec_t = WorkloadSpec(
            name=f"typed_guard_{tag}",
            axes=(Axis("i", 8),),
            tensors=spec_fp32.tensors,
            body=(
                StoreOutput(
                    "Out",
                    (ax("i"),),
                    Guard(cond_typed, Load("A", (ax("i"),)), Load("B", (ax("i"),))),
                    Domain(("i",)),
                ),
            ),
            numerics=NumericalContract(),
        )
        an_t = analyze_workload(spec_t)
        assert [a.tensor_name for a in an_t.statements[0].accesses if a.role == "read"] == ["A"], tag
        np.testing.assert_array_equal(evaluate_workload(spec_t, {"A": a_vals})["Out"], a_vals)

    # 9d. Transcendental SFU constant & INT32 axis-overflow condition must NOT be folded unsafely -> both branches retained!
    cond_sfu = Binary("lt", Unary("exp", ConstVal(0.0, DType.FP32)), ConstVal(1.0, DType.FP32))
    spec_sfu_unknown = WorkloadSpec(
        name="transcendental_guard_conservative",
        axes=(Axis("i", 8),),
        tensors=spec_fp32.tensors,
        body=(
            StoreOutput(
                "Out",
                (ax("i"),),
                Guard(cond_sfu, Load("A", (ax("i"),)), Load("B", (ax("i"),))),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    an_sfu = analyze_workload(spec_sfu_unknown)
    rd_sfu = {a.tensor_name: a for a in an_sfu.statements[0].accesses if a.role == "read"}
    assert set(rd_sfu.keys()) == {"A", "B"}
    assert rd_sfu["A"].is_compulsory is False and rd_sfu["B"].is_compulsory is False

    cond_int32_ovf = Binary(
        "lt",
        Binary("add", IndexToValue(ax("i"), DType.INT32), ConstVal(2147483647, DType.INT32)),
        ConstVal(0, DType.INT32),
    )
    spec_ovf = WorkloadSpec(
        name="int32_axis_overflow_guard_conservative",
        axes=(Axis("i", 8),),
        tensors=spec_fp32.tensors,
        body=(
            StoreOutput(
                "Out",
                (ax("i"),),
                Guard(cond_int32_ovf, Load("A", (ax("i"),)), Load("B", (ax("i"),))),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    an_ovf = analyze_workload(spec_ovf)
    rd_ovf = {a.tensor_name: a for a in an_ovf.statements[0].accesses if a.role == "read"}
    assert set(rd_ovf.keys()) == {"A", "B"}
    out_ovf = evaluate_workload(spec_ovf, {"A": a_vals, "B": b_vals})["Out"]
    # i=0 -> 2147483647 < 0 is False (B[0]); i=1..7 -> wraps to negative < 0 is True (A[1..7])!
    assert float(out_ovf[0]) == float(b_vals[0])
    np.testing.assert_array_equal(out_ovf[1:], a_vals[1:])


# ===========================================================================
# 10. ASTRA R2.5 RE-AUDIT SECTION 1.5 COUNTEREXAMPLE 3: MULTI-SLICE BIT DECODE
# ===========================================================================


def test_10_astra_r25b_multi_slice_bit_extraction_distinct_domain_counting() -> None:
    """Verify multiple distinct bit-slice extractions from the same UINT32 word sum distinct decoded domains."""
    enc4 = BitEncoding(DType.UINT32, DType.INT4, 4, signed=True, elements_per_word=8)

    def _make_two_slice_spec(m_ext: int, n_ext: int, k_ext: int) -> WorkloadSpec:
        slice_lo = Unary(
            "cast",
            SignExtend(BitExtract(Load("W", (ax("n"), ax("k"))), ConstInt(0), 4), 4, DType.INT32),
            DType.FP32,
        )
        slice_hi = Unary(
            "cast",
            SignExtend(BitExtract(Load("W", (ax("n"), ax("k"))), ConstInt(4), 4), 4, DType.INT32),
            DType.FP32,
        )
        return WorkloadSpec(
            name=f"two_bit_slices_{m_ext}x{n_ext}x{k_ext}",
            axes=(Axis("m", m_ext), Axis("n", n_ext), Axis("k", k_ext)),
            tensors=(
                TensorView("X", (m_ext, k_ext), DType.FP32, "input"),
                TensorView("W", (n_ext, k_ext), DType.UINT32, "input", storage_encoding=enc4),
                TensorView("Y", (m_ext, n_ext), DType.FP32, "output"),
            ),
            body=(
                StoreOutput(
                    "Y",
                    (ax("m"), ax("n")),
                    Reduce("k", "sum", Load("X", (ax("m"), ax("k"))) * (slice_lo + slice_hi)),
                    Domain(("m", "n")),
                ),
            ),
            numerics=NumericalContract(),
        )

    # 10a. Small domain (16 x 32 x 64 -> 2,048 words -> 4,096 distinct decoded 4-bit slices, NOT max=2,048!)
    spec_small = _make_two_slice_spec(16, 32, 64)
    an_small = analyze_workload(spec_small)
    c_small = an_small.contractions[0]
    assert c_small.decoded_operand_distinct_elements == (("W", 2 * 32 * 64),)
    assert dict(c_small.hoisted_decode_op_counts) == {
        "bit_extract": 4096,
        "sign_extend": 4096,
        "cast": 4096,
        "add": 2048,
    }

    # Verify numerical accuracy against reference NumPy bit-slice extraction on (4, 8, 16)
    spec_num = _make_two_slice_spec(4, 8, 16)
    rng = np.random.default_rng(15)
    x_arr = rng.standard_normal((4, 16)).astype(np.float32)
    w_arr = rng.integers(0, 256, size=(8, 16), dtype=np.uint32)
    lo_raw = (w_arr & 0xF).astype(np.int32)
    lo_signed = np.where(lo_raw >= 8, lo_raw - 16, lo_raw).astype(np.float32)
    hi_raw = ((w_arr >> 4) & 0xF).astype(np.int32)
    hi_signed = np.where(hi_raw >= 8, hi_raw - 16, hi_raw).astype(np.float32)
    ref_y = x_arr @ (lo_signed + hi_signed).T
    got_y = evaluate_workload(spec_num, {"X": x_arr, "W": w_arr})["Y"]
    np.testing.assert_allclose(got_y, ref_y, rtol=1e-5, atol=1e-5)

    # 10b. Large domain > 65536 (64 x 1024 x 1024 -> 1,048,576 words -> 2,097,152 distinct decoded slices!)
    spec_large = _make_two_slice_spec(64, 1024, 1024)
    an_large = analyze_workload(spec_large)
    c_large = an_large.contractions[0]
    assert c_large.decoded_operand_distinct_elements == (("W", 2 * 1024 * 1024),)
    assert dict(c_large.hoisted_decode_op_counts) == {
        "bit_extract": 2 * 1024 * 1024,
        "sign_extend": 2 * 1024 * 1024,
        "cast": 2 * 1024 * 1024,
        "add": 1024 * 1024,
    }

    # 10c. Identical duplicated BitExtract expression (`bits 0..3` referenced twice) deduplicates to 2,048!
    dup_slice = Unary(
        "cast",
        SignExtend(BitExtract(Load("W", (ax("n"), ax("k"))), ConstInt(0), 4), 4, DType.INT32),
        DType.FP32,
    )
    spec_dup = WorkloadSpec(
        name="duplicate_same_bit_slice",
        axes=(Axis("m", 16), Axis("n", 32), Axis("k", 64)),
        tensors=(
            TensorView("X", (16, 64), DType.FP32, "input"),
            TensorView("W", (32, 64), DType.UINT32, "input", storage_encoding=enc4),
            TensorView("Y", (16, 32), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Y",
                (ax("m"), ax("n")),
                Reduce("k", "sum", Load("X", (ax("m"), ax("k"))) * (dup_slice + dup_slice)),
                Domain(("m", "n")),
            ),
        ),
        numerics=NumericalContract(),
    )
    an_dup = analyze_workload(spec_dup)
    assert an_dup.contractions[0].decoded_operand_distinct_elements == (("W", 32 * 64),)


# ===========================================================================
# 11. ASTRA R2.5 RE-AUDIT SECTION 1.5 COUNTEREXAMPLE 4: PACKED 4-BIT REFERENCE
# ===========================================================================


def test_11_astra_r25b_packed_4bit_hoisted_empirical_reference_and_dense_4096_invariance(
    c550_hw: HardwareProfile,
) -> None:
    """Verify packed 4-bit 64x1024x1024 hoisted decode domain, index_alu exclusion, conversion separation & <5 us L_ref."""
    compiled = compile_profile(c550_hw)
    ctx_cold = ExecutionContext("ctx_cold", timing_mode="stream_amortized", cache_protocol="rotate_all")

    enc4 = BitEncoding(DType.UINT32, DType.INT4, 4, signed=True, elements_per_word=8)
    w_dec = Unary(
        "cast",
        SignExtend(
            BitExtract(Load("WPacked", (ax("n"), floordiv(ax("k"), 8))), mod(ax("k"), 8) * 4, 4),
            4,
            DType.INT32,
        ),
        DType.FP16,
    ) * Load("WScale", (ax("n"), floordiv(ax("k"), 32)))

    # 11a. Exact Astra Section 1.5 workload with FP16 output cast (`64 * 1024 = 65,536` output conversions!):
    #      - 1,048,576 bit extractions
    #      - 1,048,576 sign extensions
    #      - 1,048,576 unpack conversions (int32 -> fp16)
    #      - 1,048,576 scale multiplications (fp16)
    #      - 65,536 output conversions (fp32 -> fp16)
    wspec_packed_f16_out = WorkloadSpec(
        name="astra_packed_4bit_64x1024x1024_f16_out",
        axes=(Axis("m", 64), Axis("n", 1024), Axis("k", 1024)),
        tensors=(
            TensorView("Act", (64, 1024), DType.FP16, "input"),
            TensorView("WPacked", (1024, 128), DType.UINT32, "input", storage_encoding=enc4),
            TensorView("WScale", (1024, 32), DType.FP16, "input"),
            TensorView("Out", (64, 1024), DType.FP16, "output"),
        ),
        body=(
            StoreOutput(
                "Out",
                (ax("m"), ax("n")),
                Unary(
                    "cast",
                    Reduce(
                        "k",
                        "sum",
                        Unary("cast", Load("Act", (ax("m"), ax("k"))), DType.FP32)
                        * Unary("cast", w_dec, DType.FP32),
                    ),
                    DType.FP16,
                ),
                Domain(("m", "n")),
            ),
        ),
        numerics=NumericalContract.standard(DType.FP16, DType.FP32),
    )
    an_p16 = analyze_workload(wspec_packed_f16_out)
    cp16 = an_p16.contractions[0]
    assert dict(cp16.hoisted_decode_op_counts) == {
        "bit_extract": 1_048_576,
        "sign_extend": 1_048_576,
        "cast": 1_048_576,
        "mul": 1_048_576,
    }
    op_p16 = OperatorSpec(
        operator_id="astra_packed_4bit_f16_out_op",
        family="generic",
        tensors=(
            TensorSpec("Act", (64, 1024), "fp16", is_input=True, is_output=False),
            TensorSpec("WPacked", (1024, 128), "uint32", is_input=True, is_output=False),
            TensorSpec("WScale", (1024, 32), "fp16", is_input=True, is_output=False),
            TensorSpec("Out", (64, 1024), "fp16", is_input=False, is_output=True),
        ),
        numerical_contract=OpNumericalContract("fp16", "fp32", "fp16"),
    )
    cw_p16 = derive_compulsory_work(op_p16, ctx_cold, analyzed=an_p16)
    assert cw_p16["matrix_flops"] == 134_217_728
    assert cw_p16["vector_fp_flops"] == 1_048_576
    assert cw_p16["int_unpack_ops"] == 2_097_152
    assert cw_p16["int_arith_ops"] == 0
    assert cw_p16["int_mul_ops"] == 0
    assert cw_p16["int_alu_ops"] == 2_097_152
    assert cw_p16["conversion_ops"] == 1_048_576 + 65_536
    assert cw_p16["conversion_ops_by_pair"] == {
        ("int32", "fp16"): 1_048_576,
        ("fp32", "fp16"): 65_536,
    }

    emp_p16 = compute_empirical_reference(op_p16, compiled, ctx_cold, analyzed=an_p16)
    terms_p16 = {t.term_id: t for t in emp_p16["terms"]}
    # Two unpack ops: 2,097,152 / 3.0685259e12 = 0.683440 us (~0.6835 us!)
    assert terms_p16["empirical_sustained_int_alu_compute"].value_us == pytest.approx(
        2_097_152.0 / (3.0685259 * 1.0e6), rel=1e-6
    )
    assert emp_p16["is_complete"] is False
    assert emp_p16["reference_status"] == "incomplete"
    assert emp_p16["missing_compatible_rate_classes"] == ("conversion_ops",)
    assert "empirical_sustained_conversion_compute_omitted" in terms_p16
    assert 0.5 < emp_p16["L_ref_empirical_us"] < 5.0

    # 11b. When compatible conversion rates ARE provided in a profile, empirical reference becomes complete!
    raw_with_cvt = c550_hw.to_dict()
    ir_map = copy.deepcopy(raw_with_cvt["core"]["instruction_rate"]["value"])
    ir_map["cvt_i32_to_f16"] = {
        "category": "conversion",
        "dtype": "int32_to_fp16",
        "evidence_ids": ["synthetic.rate.cvt_i32_to_f16"],
        "status": "measured",
        "support": "supported",
        "sustained_tflops_or_tops": 2.0,
    }
    ir_map["cvt_f32_to_f16"] = {
        "category": "conversion",
        "dtype": "fp32_to_fp16",
        "evidence_ids": ["synthetic.rate.cvt_f32_to_f16"],
        "status": "measured",
        "support": "supported",
        "sustained_tflops_or_tops": 4.0,
    }
    raw_with_cvt["core"]["instruction_rate"]["value"] = ir_map
    hw_with_cvt = HardwareProfile.from_dict(raw_with_cvt)

    emp_p16_complete = compute_empirical_reference(op_p16, hw_with_cvt, ctx_cold, analyzed=an_p16)
    assert emp_p16_complete["is_complete"] is True
    assert emp_p16_complete["reference_status"] == "complete"
    assert emp_p16_complete["missing_compatible_rate_classes"] == ()
    terms_comp = {t.term_id: t for t in emp_p16_complete["terms"]}
    expected_cvt_us = (1_048_576.0 / 2.0e6) + (65_536.0 / 4.0e6)
    assert terms_comp["empirical_sustained_conversion_compute"].value_us == pytest.approx(
        expected_cvt_us, rel=1e-9
    )
    assert emp_p16_complete["L_ref_empirical_us"] < 5.0

    # 11c. Dense 4096^3 BF16 stays complete (`bf16_cvt_fp32` covers `fp32->bf16`) at 463.483 us!
    wspec_4096 = WorkloadSpec(
        name="dense_4096_bf16_invariance",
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
    an_4096 = analyze_workload(wspec_4096)
    op_4096 = OperatorSpec(
        operator_id="dense_4096_bf16_op",
        family="generic",
        tensors=(
            TensorSpec("A", (4096, 4096), "bf16", is_input=True, is_output=False),
            TensorSpec("B", (4096, 4096), "bf16", is_input=True, is_output=False),
            TensorSpec("C", (4096, 4096), "bf16", is_input=False, is_output=True),
        ),
        numerical_contract=OpNumericalContract("bf16", "fp32", "bf16"),
    )
    emp_4096 = compute_empirical_reference(op_4096, compiled, ctx_cold, analyzed=an_4096)
    assert emp_4096["is_complete"] is True
    assert emp_4096["reference_status"] == "complete"
    assert emp_4096["dominant_term_id"] == "empirical_sustained_matrix_compute"
    assert emp_4096["L_ref_empirical_us"] == pytest.approx(463.483232, abs=0.005)
