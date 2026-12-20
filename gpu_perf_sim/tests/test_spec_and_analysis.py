"""Comprehensive randomized equivalence, semantic analysis, and Gate-2 purity tests for R1."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import re
from typing import Dict, List, Set, Tuple

import numpy as np
import pytest

from gpu_perf_sim.analysis import (
    AnalyzedWorkload,
    Cardinality,
    analyze_ownership_mismatches,
    analyze_workload,
    classify_index,
    simplify_index,
)
from gpu_perf_sim.spec import (
    AddIndex,
    AffinePredicate,
    Axis,
    Binary,
    BitEncoding,
    BitExtract,
    Collective,
    ConstInt,
    ConstVal,
    Domain,
    DType,
    Fold,
    Guard,
    IndexContract,
    IndexToValue,
    IndirectIndex,
    LetBinding,
    LinearIndex,
    Load,
    LogicalMesh,
    MulIndex,
    NumericalContract,
    Ownership,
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
    Update,
    ValueToIndex,
    Var,
    WorkloadBinding,
    WorkloadSpec,
    alpha_rename_binding,
    alpha_rename_workload,
    ax,
    evaluate_multi_rank_workload,
    evaluate_workload,
    expr_referenced_tensors,
    floordiv,
    indirect,
    lin,
    mod,
    walk_ast_scoped,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_DIR = REPO_ROOT / "src" / "gpu_perf_sim" / "spec"
ANALYSIS_DIR = REPO_ROOT / "src" / "gpu_perf_sim" / "analysis"


# ===========================================================================
# 1. STRICT GATE-2 ZERO-OPERATOR-NAME & ZERO-VENDOR-TOKEN PURITY SELF-TEST
# ===========================================================================

FORBIDDEN_OPERATOR_TOKENS: frozenset[str] = frozenset(
    {
        "gemm",
        "rmsnorm",
        "layernorm",
        "groupnorm",
        "softmax",
        "attention",
        "flashattn",
        "gqa",
        "mla",
        "paged",
        "gdn",
        "moe",
        "swiglu",
        "geglu",
        "rope",
        "conv2d",
        "conv3d",
        "deformable",
        "vit",
        "mamba",
        "w4a16",
        "im2col",
        "embeddingbag",
        "topk",
        "mcblas",
        "mccl",
        "vllm",
        "qwen",
        "dit",
    }
)

FORBIDDEN_VENDOR_TOKENS: frozenset[str] = frozenset(
    {
        "c550",
        "c600",
        "h100",
        "mi300",
        "bsm_direct",
        "xcore1000",
        "xcore1002",
        "mxcc",
        "maca",
        "cuda",
        "rocm",
        "c550machinemodel",
    }
)

FORBIDDEN_IMPORT_MODULES: frozenset[str] = frozenset(
    {
        "c550_machine_opt",
        "perf_modeler",
        "torch",
        "triton",
        "op_sim",
        "hw_probe",
    }
)

FORBIDDEN_IMPORT_SYMBOLS: frozenset[str] = frozenset(
    {
        "HardwareProfile",
        "FabricProfile",
        "C550MachineModel",
    }
)


def _split_all_tokens(text: str) -> List[str]:
    step1 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)
    step2 = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", step1)
    return [tok.lower() for tok in re.split(r"[^a-zA-Z0-9]+", step2) if tok]


def test_gate2_zero_operator_vendor_and_hardware_leaks() -> None:
    py_files = sorted(list(SPEC_DIR.rglob("*.py")) + list(ANALYSIS_DIR.rglob("*.py")))
    assert {p.relative_to(SPEC_DIR.parent).as_posix() for p in py_files} == {
        "spec/__init__.py", "spec/dtypes.py", "spec/expressions.py",
        "spec/interpreter.py", "spec/numerics.py", "spec/workload.py",
        "analysis/__init__.py", "analysis/distributed.py", "analysis/semantics.py",
        "analysis/affine_folds.py",
    }

    violations: List[str] = []
    all_forbidden_words = FORBIDDEN_OPERATOR_TOKENS | FORBIDDEN_VENDOR_TOKENS

    for path in py_files:
        rel = path.relative_to(REPO_ROOT)
        src = path.read_text(encoding="utf-8")

        # 1. Raw source line-by-line scan (covers identifiers, strings, comments, AND docstrings!)
        for line_no, line in enumerate(src.splitlines(), start=1):
            lower_line = line.lower()
            if "bsm_direct" in lower_line or "c550machinemodel" in lower_line:
                violations.append(f"{rel}:{line_no}: forbidden hardware substring in {line.strip()!r}")
            parts = _split_all_tokens(line)
            candidates: Set[str] = set(parts)
            for i in range(len(parts) - 1):
                candidates.add(parts[i] + parts[i + 1])
            hits = sorted(candidates & all_forbidden_words)
            if hits:
                violations.append(f"{rel}:{line_no}: forbidden tokens {hits} in {line.strip()!r}")

        # 2. AST import audit (0 hardware / v3 / torch / triton / op_sim dependencies)
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    roots = set(alias.name.split("."))
                    bad_mod = roots & FORBIDDEN_IMPORT_MODULES
                    if bad_mod:
                        violations.append(f"{rel}:{node.lineno}: forbidden import {alias.name!r}")
            elif isinstance(node, ast.ImportFrom):
                mod_name = node.module or ""
                roots = set(mod_name.split("."))
                if roots & FORBIDDEN_IMPORT_MODULES:
                    violations.append(f"{rel}:{node.lineno}: forbidden from-import {mod_name!r}")
                for alias in node.names:
                    if alias.name in FORBIDDEN_IMPORT_SYMBOLS or alias.name in FORBIDDEN_IMPORT_MODULES:
                        violations.append(
                            f"{rel}:{node.lineno}: forbidden imported symbol {alias.name!r}"
                        )

    assert not violations, "Gate-2 purity violations detected:\n" + "\n".join(violations)


# ===========================================================================
# 2. SPEC FRONTEND, BIT ENCODING, UNIFIED WALKER & PURITY AUDIT UNIT TESTS
# ===========================================================================


def test_dtypes_bit_encoding_and_integer_bit_views() -> None:
    enc = BitEncoding(
        storage_dtype=DType.UINT32,
        logical_dtype=DType.INT4,
        bits_per_element=4,
        signed=True,
        elements_per_word=8,
        bit_order="lsb_first",
        word_alignment_bits=32,
    )
    assert enc.is_packed
    assert enc.word_bits == 32
    assert enc.element_bit_offset(0) == 0
    assert enc.element_bit_offset(7) == 28

    msb_enc = BitEncoding(DType.UINT16, DType.UINT4, bit_order="msb_first")
    assert msb_enc.elements_per_word == 4
    assert msb_enc.element_bit_offset(0) == 12
    assert msb_enc.element_bit_offset(3) == 0

    tv_word = TensorView(
        name="PackedWords",
        shape=(16, 8),
        dtype=DType.UINT32,
        role="input",
        storage_encoding=enc,
        origin_bits=32,
    )
    assert tv_word.element_bits() == 32
    assert tv_word.effective_strides_bits() == (256, 32)
    assert tv_word.element_offset_bits((2, 3)) == 32 + 2 * 256 + 3 * 32
    assert tv_word.effective_alignment_bytes() == 4
    assert not hasattr(tv_word, "element_bytes")
    assert not hasattr(DType.INT4, "element_bytes")

    # Aliased sub-byte views sharing the same base buffer at 4-bit offset
    spec = WorkloadSpec(
        name="aliased_nibble_views",
        axes=(Axis("i", 4),),
        tensors=(
            TensorView("FullNibbles", (9,), DType.INT4, "input", base="SharedBuf", origin_bits=0),
            TensorView("ShiftedNibbles", (4,), DType.INT4, "input", base="SharedBuf", origin_bits=4),
            TensorView("Out", (4,), DType.INT16, "output"),
        ),
        body=(
            StoreOutput(
                "Out",
                (ax("i"),),
                Unary("cast", Load("ShiftedNibbles", (ax("i"),)), DType.INT16),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(accum_dtype=DType.INT32),
    )
    raw = np.array([-8, -5, -1, 0, 3, 7, -2, 4, 6], dtype=np.int8)
    out = evaluate_workload(spec, {"FullNibbles": raw})["Out"]
    np.testing.assert_array_equal(out, np.array([-5, -1, 0, 3], dtype=np.int16))


def test_unified_walker_captures_mutual_expr_index_dependencies_and_rejects_escaped_prev() -> None:
    # Load inside ValueToIndex inside Load.indices + IndexToValue inside Expr
    nested_idx = ValueToIndex(
        Binary("mul", Load("CoordMap", (ax("i"),)), ConstVal(2.0, DType.FP32)),
        rounding="floor",
        lower_bound=0,
        upper_bound=7,
    )
    expr = Binary(
        "add",
        Load("Signal", (nested_idx + indirect("LookupTbl", ax("i")),)),
        IndexToValue(ax("i") * 3 + 1, DType.FP32),
    )
    # Unified walker must discover Signal, CoordMap (inside ValueToIndex), AND LookupTbl!
    assert expr_referenced_tensors(expr) == {"Signal", "CoordMap", "LookupTbl"}
    visited_types = {type(n).__name__ for n, _ in walk_ast_scoped(expr)}
    assert {"Load", "ValueToIndex", "IndirectIndex", "IndexToValue", "LinearIndex"} <= visited_types

    # Escaped Prev outside Scan must fail validation
    bad_outside = WorkloadSpec(
        name="escaped_prev_root",
        axes=(Axis("i", 4),),
        tensors=(TensorView("Y", (4,), DType.FP32, "output"),),
        body=(StoreOutput("Y", (ax("i"),), Prev("s"), Domain(("i",))),),
        numerics=NumericalContract(),
    )
    with pytest.raises(ValueError, match="Escaped Prev"):
        bad_outside.validate()

    # Escaped Prev inside StateSlot.initial must ALSO fail validation!
    bad_in_init = WorkloadSpec(
        name="escaped_prev_in_initial",
        axes=(Axis("t", 4),),
        tensors=(TensorView("Y", (1,), DType.FP32, "output"),),
        body=(
            LetBinding(
                "rec",
                Domain(()),
                Scan(
                    axis="t",
                    slots=(
                        StateSlot(
                            name="s",
                            axes=(),
                            dtype=DType.FP32,
                            initial=Prev("s"),
                            transition=Prev("s") + ConstVal(1.0),
                        ),
                    ),
                ),
            ),
            StoreOutput("Y", (ConstInt(0),), StateAt("rec", "s", 4), Domain(())),
        ),
        numerics=NumericalContract(),
    )
    with pytest.raises(ValueError, match="Escaped Prev"):
        bad_in_init.validate()

    # Purity audit rejects injected forbidden metadata attributes
    clean = WorkloadSpec(
        name="pure_copy",
        axes=(Axis("i", 4),),
        tensors=(
            TensorView("A", (4,), DType.FP32, "input"),
            TensorView("B", (4,), DType.FP32, "output"),
        ),
        body=(StoreOutput("B", (ax("i"),), Load("A", (ax("i"),)), Domain(("i",))),),
        numerics=NumericalContract(),
    )
    clean.audit_purity()
    object.__setattr__(clean, "op_name", "secret_hint")
    with pytest.raises(ValueError):
        clean.audit_purity()


def test_value_to_index_non_finite_and_unguarded_oob_errors() -> None:
    spec_v2i = WorkloadSpec(
        name="v2i_check",
        axes=(Axis("i", 3),),
        tensors=(
            TensorView("Pts", (3,), DType.FP32, "input"),
            TensorView("Grid", (4,), DType.FP32, "input"),
            TensorView("Out", (3,), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Out",
                (ax("i"),),
                Load(
                    "Grid",
                    (ValueToIndex(Load("Pts", (ax("i"),)), rounding="floor", lower_bound=0, upper_bound=3),),
                ),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    with pytest.raises(ValueError, match="Non-finite"):
        evaluate_workload(
            spec_v2i,
            {
                "Pts": np.array([0.5, float("nan"), 1.2], dtype=np.float32),
                "Grid": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
            },
        )

    # Unguarded negative index must raise IndexError (never silently wrap around!)
    spec_oob = WorkloadSpec(
        name="unguarded_oob",
        axes=(Axis("i", 4),),
        tensors=(
            TensorView("A", (4,), DType.FP32, "input"),
            TensorView("B", (4,), DType.FP32, "output"),
        ),
        body=(
            StoreOutput("B", (ax("i"),), Load("A", (ax("i") - 1,)), Domain(("i",))),
        ),
        numerics=NumericalContract(),
    )
    with pytest.raises(IndexError, match="Out-of-bounds"):
        evaluate_workload(spec_oob, {"A": np.ones((4,), dtype=np.float32)})


# ===========================================================================
# 3. 1,200+ SEEDED RANDOMIZED SMALL-DOMAIN EQUIVALENCE EVALUATIONS
# ===========================================================================

_RANDOMIZED_EVAL_COUNTER = 0


def test_1200_seeded_randomized_interpreter_equivalences() -> None:
    """Execute 1,200 seeded randomized small-domain trials across all 7 required math families."""
    global _RANDOMIZED_EVAL_COUNTER
    rng = np.random.default_rng(20261219)
    total_trials = 0

    # -----------------------------------------------------------------------
    # Family 1 (200 trials): Dense & Batched Bilinear Contractions (+ predicates)
    # -----------------------------------------------------------------------
    for trial in range(200):
        B = int(rng.integers(1, 4))
        M = int(rng.integers(1, 6))
        N = int(rng.integers(1, 6))
        K = int(rng.integers(1, 7))
        use_causal = bool(trial % 3 == 0) and M == N
        use_int = bool(trial % 5 == 0)

        preds = (AffinePredicate((("n", 1), ("m", -1)), 0),) if use_causal else ()
        dt_in = DType.INT16 if use_int else (DType.FP16 if trial % 2 == 0 else DType.FP32)
        dt_out = DType.INT32 if use_int else DType.FP32

        spec = WorkloadSpec(
            name=f"rand_bilinear_{trial}",
            axes=(Axis("b", B), Axis("m", M), Axis("n", N), Axis("k", K)),
            tensors=(
                TensorView("L", (B, M, K), dt_in, "input"),
                TensorView("R", (B, K, N), dt_in, "input"),
                TensorView("O", (B, M, N), dt_out, "output"),
            ),
            body=(
                StoreOutput(
                    "O",
                    (ax("b"), ax("m"), ax("n")),
                    Reduce(
                        "k",
                        "sum",
                        Binary(
                            "mul",
                            Unary("cast", Load("L", (ax("b"), ax("m"), ax("k"))), dt_out),
                            Unary("cast", Load("R", (ax("b"), ax("k"), ax("n"))), dt_out),
                        ),
                    ),
                    Domain(("b", "m", "n"), preds),
                ),
            ),
            numerics=NumericalContract.standard(dt_in, dt_out),
        )
        if use_int:
            arr_l = rng.integers(-15, 16, size=(B, M, K), dtype=np.int16)
            arr_r = rng.integers(-15, 16, size=(B, K, N), dtype=np.int16)
            ref = np.matmul(arr_l.astype(np.int32), arr_r.astype(np.int32))
        else:
            np_dt = np.float16 if dt_in == DType.FP16 else np.float32
            arr_l = rng.standard_normal((B, M, K)).astype(np_dt)
            arr_r = rng.standard_normal((B, K, N)).astype(np_dt)
            ref = np.matmul(arr_l.astype(np.float32), arr_r.astype(np.float32))
        if use_causal:
            mask = np.tril(np.ones((M, N), dtype=bool))
            ref = np.where(mask[None, :, :], ref, 0)

        got = evaluate_workload(spec, {"L": arr_l, "R": arr_r})["O"]
        if use_int:
            np.testing.assert_array_equal(got, ref)
        else:
            np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
        total_trials += 1

    # -----------------------------------------------------------------------
    # Family 2 (200 trials): Composed Indices P * Table[b, t // P] + (t % P)
    # -----------------------------------------------------------------------
    for trial in range(200):
        B = int(rng.integers(1, 4))
        P = int(rng.choice([2, 3, 4]))
        n_logical_blocks = int(rng.integers(1, 4))
        T = int(rng.integers(1, n_logical_blocks * P + 1))
        num_phys_blocks = int(rng.integers(n_logical_blocks, n_logical_blocks + 5))
        D = int(rng.integers(2, 6))

        phys_idx = P * indirect("BlockTbl", ax("b"), ax("t") // P) + (ax("t") % P)
        assert isinstance(phys_idx, AddIndex)
        assert isinstance(phys_idx.left, MulIndex)

        spec = WorkloadSpec(
            name=f"rand_composed_idx_{trial}",
            axes=(Axis("b", B), Axis("t", T), Axis("d", D)),
            tensors=(
                TensorView("Q", (B, D), DType.FP32, "input"),
                TensorView("Pool", (num_phys_blocks * P, D), DType.FP32, "input"),
                TensorView(
                    "BlockTbl",
                    (B, n_logical_blocks),
                    DType.INT32,
                    "input",
                    index_contract=IndexContract(0, num_phys_blocks - 1),
                ),
                TensorView("Score", (B, T), DType.FP32, "output"),
            ),
            body=(
                StoreOutput(
                    "Score",
                    (ax("b"), ax("t")),
                    Reduce(
                        "d",
                        "sum",
                        Load("Q", (ax("b"), ax("d"))) * Load("Pool", (phys_idx, ax("d"))),
                    ),
                    Domain(("b", "t")),
                ),
            ),
            numerics=NumericalContract(),
        )
        q_arr = rng.standard_normal((B, D)).astype(np.float32)
        pool_arr = rng.standard_normal((num_phys_blocks * P, D)).astype(np.float32)
        tbl_arr = rng.integers(0, num_phys_blocks, size=(B, n_logical_blocks), dtype=np.int32)

        ref = np.zeros((B, T), dtype=np.float32)
        for b in range(B):
            for t in range(T):
                slot = P * int(tbl_arr[b, t // P]) + (t % P)
                ref[b, t] = float(np.dot(q_arr[b], pool_arr[slot]))

        got = evaluate_workload(spec, {"Q": q_arr, "Pool": pool_arr, "BlockTbl": tbl_arr})["Score"]
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
        total_trials += 1

    # -----------------------------------------------------------------------
    # Family 3 (150 trials): ValueToIndex 2D Bilinear Interpolation + Guarded OOB Neighbors
    # -----------------------------------------------------------------------
    for trial in range(150):
        H = int(rng.integers(3, 7))
        W = int(rng.integers(3, 7))
        N_pts = int(rng.integers(2, 8))

        # Deliberately generate coordinates spanning [-1.5, H + 0.5] x [-1.5, W + 0.5]
        # so out-of-bounds neighbors occur regularly and verify lazy Guard prevents IndexError!
        y_expr = Load("Coords", (ax("p"), ConstInt(0)))
        x_expr = Load("Coords", (ax("p"), ConstInt(1)))
        iy0 = ValueToIndex(y_expr, rounding="floor")
        ix0 = ValueToIndex(x_expr, rounding="floor")
        iy1 = iy0 + 1
        ix1 = ix0 + 1

        wy = y_expr - IndexToValue(iy0, DType.FP32)
        wx = x_expr - IndexToValue(ix0, DType.FP32)
        one = ConstVal(1.0, DType.FP32)
        zero = ConstVal(0.0, DType.FP32)

        def _guarded_sample(iy: AddIndex | ValueToIndex, ix: AddIndex | ValueToIndex) -> Guard:
            iy_v = IndexToValue(iy, DType.INT32)
            ix_v = IndexToValue(ix, DType.INT32)
            in_y = Binary(
                "and",
                Binary("le", ConstVal(0, DType.INT32), iy_v),
                Binary("lt", iy_v, ConstVal(H, DType.INT32)),
            )
            in_x = Binary(
                "and",
                Binary("le", ConstVal(0, DType.INT32), ix_v),
                Binary("lt", ix_v, ConstVal(W, DType.INT32)),
            )
            return Guard(Binary("and", in_y, in_x), Load("Img", (iy, ix)), zero)

        v00 = _guarded_sample(iy0, ix0)
        v01 = _guarded_sample(iy0, ix1)
        v10 = _guarded_sample(iy1, ix0)
        v11 = _guarded_sample(iy1, ix1)
        interp = (one - wy) * ((one - wx) * v00 + wx * v01) + wy * ((one - wx) * v10 + wx * v11)

        spec = WorkloadSpec(
            name=f"rand_interp2d_{trial}",
            axes=(Axis("p", N_pts),),
            tensors=(
                TensorView("Img", (H, W), DType.FP32, "input"),
                TensorView("Coords", (N_pts, 2), DType.FP32, "input"),
                TensorView("Sampled", (N_pts,), DType.FP32, "output"),
            ),
            body=(StoreOutput("Sampled", (ax("p"),), interp, Domain(("p",))),),
            numerics=NumericalContract(),
        )
        img = rng.standard_normal((H, W)).astype(np.float32)
        coords = np.empty((N_pts, 2), dtype=np.float32)
        coords[:, 0] = rng.uniform(-1.5, float(H) + 0.5, size=(N_pts,)).astype(np.float32)
        coords[:, 1] = rng.uniform(-1.5, float(W) + 0.5, size=(N_pts,)).astype(np.float32)

        ref = np.zeros((N_pts,), dtype=np.float32)
        for p in range(N_pts):
            yf, xf = float(coords[p, 0]), float(coords[p, 1])
            y0, x0 = math.floor(yf), math.floor(xf)
            dy, dx = yf - y0, xf - x0

            def _ref_read(r: int, c: int) -> float:
                return float(img[r, c]) if (0 <= r < H and 0 <= c < W) else 0.0

            ref[p] = (1.0 - dy) * ((1.0 - dx) * _ref_read(y0, x0) + dx * _ref_read(y0, x0 + 1)) + dy * (
                (1.0 - dx) * _ref_read(y0 + 1, x0) + dx * _ref_read(y0 + 1, x0 + 1)
            )

        got = evaluate_workload(spec, {"Img": img, "Coords": coords})["Sampled"]
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
        total_trials += 1

    # -----------------------------------------------------------------------
    # Family 4 (150 trials): SegmentedAxis with Empty Segments (e.g. (0, 3, 0, 5))
    # -----------------------------------------------------------------------
    for trial in range(150):
        if trial == 0:
            lengths = (0, 3, 0, 5)
        else:
            n_segs = int(rng.integers(3, 7))
            raw_lens = [int(rng.integers(0, 7)) for _ in range(n_segs)]
            # Force at least one empty segment n(p) == 0 in every trial!
            raw_lens[trial % n_segs] = 0
            lengths = tuple(raw_lens)

        B = len(lengths)
        max_cap = max(8, max(lengths) + 1)
        D = int(rng.integers(2, 5))
        use_csr_expr = bool(trial % 2 == 1)

        if use_csr_expr:
            offsets = np.zeros((B + 1,), dtype=np.int32)
            offsets[1:] = np.cumsum(lengths, dtype=np.int32)
            total_toks = max(1, int(offsets[-1]))
            seg_ax = SegmentedAxis(
                name="s",
                parent_axes=("b",),
                lower=Load("Offsets", (ax("b"),)),
                upper=Load("Offsets", (ax("b") + 1,)),
                static_upper_bound=max_cap,
            )
            spec = WorkloadSpec(
                name=f"rand_seg_csr_{trial}",
                axes=(Axis("b", B), seg_ax, Axis("d", D)),
                tensors=(
                    TensorView("Offsets", (B + 1,), DType.INT32, "input"),
                    TensorView("Data", (total_toks, D), DType.FP32, "input"),
                    TensorView("SegSum", (B, D), DType.FP32, "output"),
                    TensorView("SegMax", (B,), DType.FP32, "output"),
                ),
                body=(
                    StoreOutput(
                        "SegSum",
                        (ax("b"), ax("d")),
                        Reduce("s", "sum", Load("Data", (ax("s"), ax("d")))),
                        Domain(("b", "d")),
                    ),
                    StoreOutput(
                        "SegMax",
                        (ax("b"),),
                        Reduce("s", "max", Load("Data", (ax("s"), ConstInt(0)))),
                        Domain(("b",)),
                    ),
                ),
                numerics=NumericalContract(),
            )
            data_arr = rng.standard_normal((total_toks, D)).astype(np.float32)
            binding = WorkloadBinding(segment_lengths={"s": lengths})
            outs = evaluate_workload(spec, {"Offsets": offsets, "Data": data_arr}, binding=binding)

            ref_sum = np.zeros((B, D), dtype=np.float32)
            ref_max = np.full((B,), -np.inf, dtype=np.float32)
            for b in range(B):
                lo_i, hi_i = int(offsets[b]), int(offsets[b + 1])
                if hi_i > lo_i:
                    ref_sum[b] = np.sum(data_arr[lo_i:hi_i], axis=0)
                    ref_max[b] = np.max(data_arr[lo_i:hi_i, 0])
            np.testing.assert_allclose(outs["SegSum"], ref_sum, rtol=1e-5, atol=1e-5)
            np.testing.assert_array_equal(np.isneginf(outs["SegMax"]), np.isneginf(ref_max))
            finite = ~np.isneginf(ref_max)
            np.testing.assert_allclose(outs["SegMax"][finite], ref_max[finite], rtol=1e-5, atol=1e-5)
        else:
            seg_ax = SegmentedAxis(
                name="s",
                parent_axes=("b",),
                lower=0,
                upper=max_cap,
                static_upper_bound=max_cap,
            )
            spec = WorkloadSpec(
                name=f"rand_seg_bind_{trial}",
                axes=(Axis("b", B), seg_ax, Axis("d", D)),
                tensors=(
                    TensorView("PadData", (B, max_cap, D), DType.FP32, "input"),
                    TensorView("SegSum", (B, D), DType.FP32, "output"),
                    TensorView("SegProd", (B,), DType.FP32, "output"),
                ),
                body=(
                    StoreOutput(
                        "SegSum",
                        (ax("b"), ax("d")),
                        Reduce("s", "sum", Load("PadData", (ax("b"), ax("s"), ax("d")))),
                        Domain(("b", "d")),
                    ),
                    StoreOutput(
                        "SegProd",
                        (ax("b"),),
                        Reduce("s", "prod", Load("PadData", (ax("b"), ax("s"), ConstInt(0)))),
                        Domain(("b",)),
                    ),
                ),
                numerics=NumericalContract(),
            )
            pad_arr = rng.uniform(0.5, 1.5, size=(B, max_cap, D)).astype(np.float32)
            binding = WorkloadBinding(segment_lengths={"s": lengths})
            outs = evaluate_workload(spec, {"PadData": pad_arr}, binding=binding)

            ref_sum = np.zeros((B, D), dtype=np.float32)
            ref_prod = np.ones((B,), dtype=np.float32)
            for b, slen in enumerate(lengths):
                if slen > 0:
                    ref_sum[b] = np.sum(pad_arr[b, :slen], axis=0)
                    ref_prod[b] = float(np.prod(pad_arr[b, :slen, 0]))
            np.testing.assert_allclose(outs["SegSum"], ref_sum, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(outs["SegProd"], ref_prod, rtol=1e-5, atol=1e-5)
        total_trials += 1

    # -----------------------------------------------------------------------
    # Family 5 (200 trials): Multi-Slot Tensor Scan (Scalar + Vector + Matrix Rank-1)
    #   Verifying: simultaneous advance, algebraic lower-triangular operator equivalence,
    #   zero decay gamma_t == 0, masked steps, empty scan, and StateAt(prefix_length=0..5)!
    # -----------------------------------------------------------------------
    L_steps = 5
    for trial in range(200):
        B = int(rng.integers(1, 3))
        D0 = int(rng.integers(2, 4))
        D1 = int(rng.integers(2, 4))
        is_empty_scan = bool(trial % 25 == 0)
        has_masked_step = bool(trial % 20 == 1) and not is_empty_scan

        seg_t = (
            SegmentedAxis("t", ("b",), 0, L_steps, static_upper_bound=L_steps)
            if is_empty_scan
            else Axis("t", L_steps)
        )
        scan_preds = (AffinePredicate((("t", 1),), 2),) if has_masked_step else ()

        # 3 simultaneous slots:
        # 1) Scalar slot "sc": sc_t = gamma[b, t] * Prev("sc") + alpha[b, t]
        # 2) Matrix slot "mat" (D0, D1): mat_t[i, j] = gamma[b, t] * Prev("mat", (i, j)) + u[b, t, i] * v[b, t, j]
        # 3) Vector slot "vec" (D0): vec_t[i] = gamma[b, t] * Prev("vec", (i,)) + sum_j Prev("mat", (i, j)) * q[b, t, j]
        #    (Notice "vec" reads Prev("mat") from t-1 simultaneously, NEVER seeing mat_t!)
        slot_sc = StateSlot(
            name="sc",
            axes=(),
            dtype=DType.FP64,
            initial=Load("InitSc", (ax("b"),)),
            transition=Load("Gamma", (ax("b"), ax("t"))) * Prev("sc") + Load("Alpha", (ax("b"), ax("t"))),
        )
        slot_mat = StateSlot(
            name="mat",
            axes=(Axis("i", D0), Axis("j", D1)),
            dtype=DType.FP64,
            initial=Load("InitMat", (ax("b"), ax("i"), ax("j"))),
            transition=(
                Load("Gamma", (ax("b"), ax("t"))) * Prev("mat", (ax("i"), ax("j")))
                + Load("U", (ax("b"), ax("t"), ax("i"))) * Load("V", (ax("b"), ax("t"), ax("j")))
            ),
        )
        slot_vec = StateSlot(
            name="vec",
            axes=(Axis("i", D0),),
            dtype=DType.FP64,
            initial=Load("InitVec", (ax("b"), ax("i"))),
            transition=(
                Load("Gamma", (ax("b"), ax("t"))) * Prev("vec", (ax("i"),))
                + Fold(
                    axes=("j_red",),
                    combine="sum",
                    expr=Prev("mat", (ax("i"), ax("j_red"))) * Load("Q", (ax("b"), ax("t"), ax("j_red"))),
                )
            ),
        )

        max_ver = 0 if is_empty_scan else L_steps
        spec = WorkloadSpec(
            name=f"rand_multislot_scan_{trial}",
            axes=(
                Axis("b", B),
                seg_t,
                Axis("j_red", D1),
                Axis("ver", max_ver + 1),
                Axis("oi", D0),
                Axis("oj", D1),
            ),
            tensors=(
                TensorView("InitSc", (B,), DType.FP64, "input"),
                TensorView("InitVec", (B, D0), DType.FP64, "input"),
                TensorView("InitMat", (B, D0, D1), DType.FP64, "input"),
                TensorView("Gamma", (B, L_steps), DType.FP64, "input"),
                TensorView("Alpha", (B, L_steps), DType.FP64, "input"),
                TensorView("U", (B, L_steps, D0), DType.FP64, "input"),
                TensorView("V", (B, L_steps, D1), DType.FP64, "input"),
                TensorView("Q", (B, L_steps, D1), DType.FP64, "input"),
                TensorView("AllSc", (B, max_ver + 1), DType.FP64, "output"),
                TensorView("AllVec", (B, max_ver + 1, D0), DType.FP64, "output"),
                TensorView("AllMat", (B, max_ver + 1, D0, D1), DType.FP64, "output"),
            ),
            body=(
                LetBinding(
                    name="rec",
                    domain=Domain(("b",)),
                    expr=Scan(
                        axis="t",
                        slots=(slot_sc, slot_mat, slot_vec),
                        emit=("final" if trial % 2 == 0 else "prefix"),
                        order="associative_if_allowed",
                        predicates=scan_preds,
                    ),
                ),
                StoreOutput(
                    "AllSc",
                    (ax("b"), ax("ver")),
                    StateAt("rec", "sc", ax("ver"), (ax("b"),)),
                    Domain(("b", "ver")),
                ),
                StoreOutput(
                    "AllVec",
                    (ax("b"), ax("ver"), ax("oi")),
                    StateAt("rec", "vec", ax("ver"), (ax("b"), ax("oi"))),
                    Domain(("b", "ver", "oi")),
                ),
                StoreOutput(
                    "AllMat",
                    (ax("b"), ax("ver"), ax("oi"), ax("oj")),
                    StateAt("rec", "mat", ax("ver"), (ax("oi"), ax("oj"))),  # tests implicit outer (b,) too!
                    Domain(("b", "ver", "oi", "oj")),
                ),
            ),
            numerics=NumericalContract(accum_dtype=DType.FP64),
        )

        init_sc = rng.standard_normal((B,))
        init_vec = rng.standard_normal((B, D0))
        init_mat = rng.standard_normal((B, D0, D1))
        gamma = rng.uniform(-1.1, 1.1, size=(B, L_steps))
        # Inject exact zero decay gamma_t == 0.0 on half the trials!
        if trial % 2 == 0:
            gamma[:, int(rng.integers(0, L_steps))] = 0.0
        alpha = rng.standard_normal((B, L_steps))
        u_arr = rng.standard_normal((B, L_steps, D0))
        v_arr = rng.standard_normal((B, L_steps, D1))
        q_arr = rng.standard_normal((B, L_steps, D1))

        bind = WorkloadBinding(segment_lengths={"t": tuple(0 for _ in range(B))}) if is_empty_scan else None
        outs = evaluate_workload(
            spec,
            {
                "InitSc": init_sc,
                "InitVec": init_vec,
                "InitMat": init_mat,
                "Gamma": gamma,
                "Alpha": alpha,
                "U": u_arr,
                "V": v_arr,
                "Q": q_arr,
            },
            binding=bind,
        )

        if is_empty_scan:
            np.testing.assert_allclose(outs["AllSc"][:, 0], init_sc, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(outs["AllVec"][:, 0], init_vec, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(outs["AllMat"][:, 0], init_mat, rtol=1e-12, atol=1e-12)
        else:
            # Verify against BOTH sequential reference AND algebraic lower-triangular transition operator!
            eff_g = gamma.copy()
            eff_a = alpha.copy()
            eff_u = u_arr.copy()
            eff_q = q_arr.copy()
            if has_masked_step:
                # Predicate t <= 2 masks out t = 3, 4 -> equivalent to gamma = 1, additive input = 0
                eff_g[:, 3:] = 1.0
                eff_a[:, 3:] = 0.0
                eff_u[:, 3:, :] = 0.0
                eff_q[:, 3:, :] = 0.0

            # Algebraic lower-triangular decay operator M[b, k, s] = prod_{r=s}^{k-1} eff_g[b, r]
            # for version k in 0..5 and source version s in 0..k (works identically when eff_g == 0.0!):
            alg_mat = np.zeros((B, L_steps + 1, D0, D1), dtype=np.float64)
            alg_sc = np.zeros((B, L_steps + 1), dtype=np.float64)
            for b in range(B):
                for k in range(L_steps + 1):
                    # Initial state contribution (s = 0): decays across steps 0..k-1
                    decay_0 = float(np.prod(eff_g[b, :k])) if k > 0 else 1.0
                    sc_k = decay_0 * init_sc[b]
                    mat_k = decay_0 * init_mat[b]
                    for s in range(k):
                        decay_s = float(np.prod(eff_g[b, s + 1 : k])) if (s + 1 < k) else 1.0
                        sc_k += decay_s * eff_a[b, s]
                        mat_k = mat_k + decay_s * np.outer(eff_u[b, s], v_arr[b, s])
                    alg_sc[b, k] = sc_k
                    alg_mat[b, k] = mat_k

            # Sequential simultaneous reference for coupled vector slot reading previous version alg_mat[b, t]
            seq_vec = np.zeros((B, L_steps + 1, D0), dtype=np.float64)
            seq_vec[:, 0, :] = init_vec
            for t in range(L_steps):
                for b in range(B):
                    seq_vec[b, t + 1] = eff_g[b, t] * seq_vec[b, t] + alg_mat[b, t] @ eff_q[b, t]

            # Check EVERY prefix_length = 0..5!
            np.testing.assert_allclose(outs["AllSc"], alg_sc, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(outs["AllMat"], alg_mat, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(outs["AllVec"], seq_vec, rtol=1e-11, atol=1e-11)
        total_trials += 1

    # -----------------------------------------------------------------------
    # Family 6 (150 trials): Packed 4-bit BitExtract + SignExtend + Group Scaling
    # -----------------------------------------------------------------------
    for trial in range(150):
        M = int(rng.integers(1, 5))
        N = int(rng.integers(1, 5))
        n_words = int(rng.integers(1, 4))
        K = n_words * 8  # 8 x 4-bit nibbles per 32-bit word
        G = 4 if (trial % 2 == 0) else 8
        use_signed = bool(trial % 3 != 0)

        enc = BitEncoding(DType.UINT32, DType.INT4 if use_signed else DType.UINT4, 4, use_signed, 8)
        word_load = Load("WPacked", (ax("n"), ax("k") // 8))
        raw_nibble = BitExtract(word_load, (ax("k") % 8) * 4, 4, signed=False)
        decoded_i32 = (
            SignExtend(raw_nibble, 4, DType.INT32)
            if use_signed
            else Unary("cast", raw_nibble, DType.INT32)
        )
        dequant_w = Unary("cast", decoded_i32, DType.FP32) * Load("Scale", (ax("n"), ax("k") // G))

        spec = WorkloadSpec(
            name=f"rand_bitextract_{trial}",
            axes=(Axis("m", M), Axis("n", N), Axis("k", K)),
            tensors=(
                TensorView("Act", (M, K), DType.FP32, "input"),
                TensorView(
                    "WPacked",
                    (N, n_words),
                    DType.UINT32,
                    "input",
                    storage_encoding=enc,
                ),
                TensorView("Scale", (N, K // G), DType.FP32, "input"),
                TensorView("Out", (M, N), DType.FP32, "output"),
            ),
            body=(
                StoreOutput(
                    "Out",
                    (ax("m"), ax("n")),
                    Reduce("k", "sum", Load("Act", (ax("m"), ax("k"))) * dequant_w),
                    Domain(("m", "n")),
                ),
            ),
            numerics=NumericalContract(),
        )

        act = rng.standard_normal((M, K)).astype(np.float32)
        scale = rng.uniform(0.05, 0.5, size=(N, K // G)).astype(np.float32)
        if use_signed:
            q_vals = rng.integers(-8, 8, size=(N, K), dtype=np.int32)
        else:
            q_vals = rng.integers(0, 16, size=(N, K), dtype=np.int32)

        packed = np.zeros((N, n_words), dtype=np.uint32)
        for w_i in range(n_words):
            acc_w = np.zeros((N,), dtype=np.uint32)
            for nib in range(8):
                raw4 = (q_vals[:, w_i * 8 + nib] & 0xF).astype(np.uint32)
                acc_w |= raw4 << np.uint32(nib * 4)
            packed[:, w_i] = acc_w

        expanded_scale = np.repeat(scale, G, axis=1)
        w_ref = q_vals.astype(np.float32) * expanded_scale
        ref_out = act @ w_ref.T

        got = evaluate_workload(spec, {"Act": act, "WPacked": packed, "Scale": scale})["Out"]
        np.testing.assert_allclose(got, ref_out, rtol=1e-5, atol=1e-5)
        total_trials += 1

    # -----------------------------------------------------------------------
    # Family 7 (150 trials): 2D & 3D Sliding-Window Stencils (s*o + k*d - pad) with Boundary Guards
    # -----------------------------------------------------------------------
    for trial in range(150):
        is_3d = bool(trial % 2 == 1)
        s = int(rng.choice([1, 2]))
        d = int(rng.choice([1, 2]))
        pad = int(rng.choice([0, 1]))

        if not is_3d:
            H_in, W_in = int(rng.integers(4, 8)), int(rng.integers(4, 8))
            KH, KW = int(rng.integers(2, 4)), int(rng.integers(2, 4))
            H_out = max(1, (H_in + 2 * pad - d * (KH - 1) - 1) // s + 1)
            W_out = max(1, (W_in + 2 * pad - d * (KW - 1) - 1) // s + 1)

            ih = lin(("oh", s), ("kh", d), offset=-pad)
            iw = lin(("ow", s), ("kw", d), offset=-pad)
            ih_v, iw_v = IndexToValue(ih, DType.INT32), IndexToValue(iw, DType.INT32)
            in_bounds = Binary(
                "and",
                Binary(
                    "and",
                    Binary("le", ConstVal(0, DType.INT32), ih_v),
                    Binary("lt", ih_v, ConstVal(H_in, DType.INT32)),
                ),
                Binary(
                    "and",
                    Binary("le", ConstVal(0, DType.INT32), iw_v),
                    Binary("lt", iw_v, ConstVal(W_in, DType.INT32)),
                ),
            )
            guarded_x = Guard(in_bounds, Load("X", (ih, iw)), ConstVal(0.0, DType.FP32))
            spec = WorkloadSpec(
                name=f"rand_stencil2d_{trial}",
                axes=(
                    Axis("oh", H_out),
                    Axis("ow", W_out),
                    Axis("kh", KH),
                    Axis("kw", KW),
                ),
                tensors=(
                    TensorView("X", (H_in, W_in), DType.FP32, "input"),
                    TensorView("F", (KH, KW), DType.FP32, "input"),
                    TensorView("Y", (H_out, W_out), DType.FP32, "output"),
                ),
                body=(
                    StoreOutput(
                        "Y",
                        (ax("oh"), ax("ow")),
                        Reduce(("kh", "kw"), "sum", guarded_x * Load("F", (ax("kh"), ax("kw")))),
                        Domain(("oh", "ow")),
                    ),
                ),
                numerics=NumericalContract(),
            )
            x_arr = rng.standard_normal((H_in, W_in)).astype(np.float32)
            f_arr = rng.standard_normal((KH, KW)).astype(np.float32)
            ref = np.zeros((H_out, W_out), dtype=np.float32)
            for oh in range(H_out):
                for ow in range(W_out):
                    acc = 0.0
                    for kh in range(KH):
                        for kw in range(KW):
                            rh = s * oh + d * kh - pad
                            rw = s * ow + d * kw - pad
                            if 0 <= rh < H_in and 0 <= rw < W_in:
                                acc += float(x_arr[rh, rw]) * float(f_arr[kh, kw])
                    ref[oh, ow] = acc
            got = evaluate_workload(spec, {"X": x_arr, "F": f_arr})["Y"]
            np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
        else:
            D_in, H_in, W_in = 4, 4, 5
            KD, KH, KW = 2, 2, 2
            D_out = max(1, (D_in + 2 * pad - d * (KD - 1) - 1) // s + 1)
            H_out = max(1, (H_in + 2 * pad - d * (KH - 1) - 1) // s + 1)
            W_out = max(1, (W_in + 2 * pad - d * (KW - 1) - 1) // s + 1)

            id_ix = lin(("od", s), ("kd", d), offset=-pad)
            ih_ix = lin(("oh", s), ("kh", d), offset=-pad)
            iw_ix = lin(("ow", s), ("kw", d), offset=-pad)

            def _axis_ok(ix_e: LinearIndex, lim: int) -> Binary:
                v = IndexToValue(ix_e, DType.INT32)
                return Binary(
                    "and",
                    Binary("le", ConstVal(0, DType.INT32), v),
                    Binary("lt", v, ConstVal(lim, DType.INT32)),
                )

            ok3 = Binary("and", Binary("and", _axis_ok(id_ix, D_in), _axis_ok(ih_ix, H_in)), _axis_ok(iw_ix, W_in))
            guarded_x3 = Guard(ok3, Load("X", (id_ix, ih_ix, iw_ix)), ConstVal(0.0, DType.FP32))
            spec = WorkloadSpec(
                name=f"rand_stencil3d_{trial}",
                axes=(
                    Axis("od", D_out),
                    Axis("oh", H_out),
                    Axis("ow", W_out),
                    Axis("kd", KD),
                    Axis("kh", KH),
                    Axis("kw", KW),
                ),
                tensors=(
                    TensorView("X", (D_in, H_in, W_in), DType.FP32, "input"),
                    TensorView("F", (KD, KH, KW), DType.FP32, "input"),
                    TensorView("Y", (D_out, H_out, W_out), DType.FP32, "output"),
                ),
                body=(
                    StoreOutput(
                        "Y",
                        (ax("od"), ax("oh"), ax("ow")),
                        Reduce(
                            ("kd", "kh", "kw"),
                            "sum",
                            guarded_x3 * Load("F", (ax("kd"), ax("kh"), ax("kw"))),
                        ),
                        Domain(("od", "oh", "ow")),
                    ),
                ),
                numerics=NumericalContract(),
            )
            x_arr = rng.standard_normal((D_in, H_in, W_in)).astype(np.float32)
            f_arr = rng.standard_normal((KD, KH, KW)).astype(np.float32)
            ref = np.zeros((D_out, H_out, W_out), dtype=np.float32)
            for od in range(D_out):
                for oh in range(H_out):
                    for ow in range(W_out):
                        acc = 0.0
                        for kd in range(KD):
                            for kh in range(KH):
                                for kw in range(KW):
                                    rd = s * od + d * kd - pad
                                    rh = s * oh + d * kh - pad
                                    rw = s * ow + d * kw - pad
                                    if 0 <= rd < D_in and 0 <= rh < H_in and 0 <= rw < W_in:
                                        acc += float(x_arr[rd, rh, rw]) * float(f_arr[kd, kh, kw])
                        ref[od, oh, ow] = acc
            got = evaluate_workload(spec, {"X": x_arr, "F": f_arr})["Y"]
            np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
        total_trials += 1

    _RANDOMIZED_EVAL_COUNTER = total_trials
    assert total_trials == 1200


def test_updates_and_multirank_collectives_in_interpreter() -> None:
    # Update: sum, max, min, cas_inc
    spec_upd = WorkloadSpec(
        name="scatter_updates",
        axes=(Axis("i", 6),),
        tensors=(
            TensorView("Idx", (6,), DType.INT32, "input", index_contract=IndexContract(0, 3)),
            TensorView("Val", (6,), DType.FP32, "input"),
            TensorView("AccSum", (4,), DType.FP32, "inout"),
            TensorView("AccMax", (4,), DType.FP32, "inout"),
            TensorView("Hits", (4,), DType.INT32, "inout"),
        ),
        body=(
            Update("AccSum", (indirect("Idx", ax("i")),), Load("Val", (ax("i"),)), "sum", Domain(("i",))),
            Update("AccMax", (indirect("Idx", ax("i")),), Load("Val", (ax("i"),)), "max", Domain(("i",))),
            Update("Hits", (indirect("Idx", ax("i")),), ConstVal(1, DType.INT32), "cas_inc", Domain(("i",))),
        ),
        numerics=NumericalContract(),
    )
    outs = evaluate_workload(
        spec_upd,
        {
            "Idx": np.array([0, 2, 0, 3, 2, 0], dtype=np.int32),
            "Val": np.array([1.5, -2.0, 3.0, 4.0, 5.0, -1.0], dtype=np.float32),
            "AccSum": np.zeros((4,), dtype=np.float32),
            "AccMax": np.full((4,), -100.0, dtype=np.float32),
            "Hits": np.zeros((4,), dtype=np.int32),
        },
    )
    np.testing.assert_allclose(outs["AccSum"], np.array([3.5, 0.0, 3.0, 4.0], dtype=np.float32))
    np.testing.assert_allclose(outs["AccMax"], np.array([3.0, -100.0, 5.0, 4.0], dtype=np.float32))
    np.testing.assert_array_equal(outs["Hits"], np.array([3, 0, 2, 1], dtype=np.int32))

    # Multi-rank Collective: 4-rank allreduce + alltoall
    spec_coll = WorkloadSpec(
        name="mesh_collectives",
        axes=(Axis("i", 4),),
        tensors=(
            TensorView("LocalIn", (4,), DType.FP32, "input"),
            TensorView("Reduced", (4,), DType.FP32, "output"),
            TensorView("Exchanged", (4,), DType.FP32, "output"),
        ),
        body=(
            Collective("allreduce", "LocalIn", "Reduced", mesh_axis="tp", reduction="sum"),
            Collective("alltoall", "LocalIn", "Exchanged", mesh_axis="tp"),
        ),
        numerics=NumericalContract(),
        mesh=LogicalMesh((("tp", 4),)),
    )
    rank_ins = [{"LocalIn": np.arange(r * 10, r * 10 + 4, dtype=np.float32)} for r in range(4)]
    rank_outs = evaluate_multi_rank_workload(spec_coll, rank_ins)
    expected_sum = sum(d["LocalIn"] for d in rank_ins)
    for r in range(4):
        np.testing.assert_allclose(rank_outs[r]["Reduced"], expected_sum)
        np.testing.assert_allclose(
            rank_outs[r]["Exchanged"],
            np.array([0 + r, 10 + r, 20 + r, 30 + r], dtype=np.float32),
        )


# ===========================================================================
# 4. TARGET-INDEPENDENT SEMANTIC ANALYZER CORRECTNESS TESTS
# ===========================================================================


def test_cardinality_fixes_diagonal_x_ii_and_floordiv_2i_over_2() -> None:
    # Test even on large N = 100,000 so brute-force enumeration would not trigger,
    # proving exact Q-rank bijection and Euclidean simplification work analytically!
    N = 100_000
    spec = WorkloadSpec(
        name="coupled_cardinality_proof",
        axes=(Axis("i", N),),
        tensors=(
            TensorView("Mat", (N, N), DType.FP32, "input"),
            TensorView("VecA", (N,), DType.FP32, "input"),
            TensorView("VecB", (2 * N,), DType.FP32, "input"),
            TensorView("Grid", (N // 4, 4), DType.FP32, "input"),
            TensorView("Out", (N,), DType.FP32, "output"),
        ),
        body=(
            StoreOutput(
                "Out",
                (ax("i"),),
                (
                    Load("Mat", (ax("i"), ax("i")))
                    + Load("VecA", ((ax("i") * 2) // 2,))
                    + Load("VecB", ((ax("i") * 3 + 1) // 2,))
                    + Load("Grid", (ax("i") // 4, ax("i") % 4))
                ),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    assert simplify_index((ax("i") * 2) // 2) == ax("i")
    analyzed = analyze_workload(spec)
    acc_by_name = {a.tensor_name: a for a in analyzed.statements[0].accesses}

    # X[i, i] diagonal MUST be exact N, NOT N^2!
    assert acc_by_name["Mat"].cardinality == Cardinality(N, N, float(N), "exact")
    assert acc_by_name["Mat"].distinct_elements == N
    assert acc_by_name["Mat"].index_class == "affine"

    # floor(2*i / 2) MUST be exact N, NOT N/2!
    assert acc_by_name["VecA"].cardinality == Cardinality(N, N, float(N), "exact")

    # floor((3*i + 1) / 2) has |coeff|=3 >= divisor=2 -> strictly injective -> exact N!
    assert acc_by_name["VecB"].cardinality == Cardinality(N, N, float(N), "exact")

    # (i // 4, i % 4) joint Euclidean bijection -> exact N!
    assert acc_by_name["Grid"].cardinality == Cardinality(N, N, float(N), "exact")
    assert acc_by_name["Grid"].index_class == "piecewise_quasi_affine"


def test_index_classification_all_four_classes() -> None:
    tmap = {
        "BoundedTbl": TensorView(
            "BoundedTbl", (16,), DType.INT32, "input", index_contract=IndexContract(0, 63)
        ),
        "UnboundedTbl": TensorView("UnboundedTbl", (16,), DType.INT32, "input"),
        "Coords": TensorView("Coords", (16,), DType.FP32, "input"),
    }
    assert classify_index(ax("i") * 4 + 3, tmap) == "affine"
    assert classify_index((ax("i") * 2) // 2, tmap) == "affine"
    assert classify_index(ax("i") // 8 + (ax("i") % 8) * 16, tmap) == "piecewise_quasi_affine"
    assert (
        classify_index(16 * indirect("BoundedTbl", ax("i") // 16) + (ax("i") % 16), tmap)
        == "value_dependent_bounded"
    )
    assert classify_index(indirect("UnboundedTbl", ax("i")), tmap) == "general_value_dependent"
    assert (
        classify_index(
            ValueToIndex(Load("Coords", (ax("i"),)), rounding="floor", lower_bound=0, upper_bound=31),
            tmap,
        )
        == "value_dependent_bounded"
    )
    assert (
        classify_index(ValueToIndex(Load("Coords", (ax("i"),)), rounding="floor"), tmap)
        == "general_value_dependent"
    )


def test_indirect_bit_decoded_and_segmented_contractions_recognized() -> None:
    P = 16
    enc = BitEncoding(DType.UINT32, DType.INT4, 4, True, 8)
    phys_slot = P * indirect("BlockTbl", ax("b"), ax("s") // P) + (ax("s") % P)
    w_decoded = Unary(
        "cast",
        SignExtend(
            BitExtract(Load("WPacked", (ax("n"), ax("k") // 8)), (ax("k") % 8) * 4, 4),
            4,
            DType.INT32,
        ),
        DType.FP16,
    ) * Load("WScale", (ax("n"), ax("k") // 32))

    seg_s = SegmentedAxis("s", ("b",), 0, 64, static_upper_bound=64)

    spec = WorkloadSpec(
        name="generalized_bilinear_contractions",
        axes=(Axis("b", 4), seg_s, Axis("m", 32), Axis("n", 64), Axis("k", 128)),
        tensors=(
            TensorView("Q", (4, 128), DType.FP16, "input"),
            TensorView("CachePool", (256, 128), DType.FP16, "input"),
            TensorView(
                "BlockTbl",
                (4, 4),
                DType.INT32,
                "input",
                index_contract=IndexContract(0, 15),
            ),
            TensorView("Scores", (4, 64), DType.FP32, "output"),
            TensorView("Act", (32, 128), DType.FP16, "input"),
            TensorView("WPacked", (64, 16), DType.UINT32, "input", storage_encoding=enc),
            TensorView("WScale", (64, 4), DType.FP16, "input"),
            TensorView("Proj", (32, 64), DType.FP32, "output"),
        ),
        body=(
            # Statement 0: Indirect + Segmented bilinear contraction!
            StoreOutput(
                "Scores",
                (ax("b"), ax("s")),
                Reduce(
                    "k",
                    "sum",
                    Unary("cast", Load("Q", (ax("b"), ax("k"))), DType.FP32)
                    * Unary("cast", Load("CachePool", (phys_slot, ax("k"))), DType.FP32),
                ),
                Domain(("b", "s")),
            ),
            # Statement 1: Bit-decoded + Group-scaled bilinear contraction!
            StoreOutput(
                "Proj",
                (ax("m"), ax("n")),
                Reduce(
                    "k",
                    "sum",
                    Unary("cast", Load("Act", (ax("m"), ax("k"))), DType.FP32)
                    * Unary("cast", w_decoded, DType.FP32),
                ),
                Domain(("m", "n")),
            ),
        ),
        numerics=NumericalContract.standard(DType.FP16, DType.FP32),
    )

    binding = WorkloadBinding(segment_lengths={"s": (0, 12, 0, 20)})
    analyzed = analyze_workload(spec, binding=binding)
    assert len(analyzed.contractions) == 2

    c_ind = analyzed.contractions[0]
    assert c_ind.algebraic_class == "bilinear_reduction"
    assert c_ind.has_indirect_operand is True
    assert c_ind.operand_access_class == "value_dependent_bounded"
    assert c_ind.has_segmented_domain is True
    assert c_ind.segmented_axes == ("s",)
    assert c_ind.k_axes == ("k",)
    # Active MACs with lengths (0, 12, 0, 20) -> 32 active (b, s) pairs * 128 k = 4096 exact!
    assert c_ind.active_macs == Cardinality.exact(32 * 128)
    assert c_ind.active_flops == float(2 * 32 * 128)

    c_bit = analyzed.contractions[1]
    assert c_bit.algebraic_class == "bilinear_reduction"
    assert c_bit.has_bit_decoded_operand is True
    assert c_bit.has_indirect_operand is False
    assert c_bit.operand_access_class == "piecewise_quasi_affine"
    assert c_bit.m_axes == ("m",)
    assert c_bit.n_axes == ("n",)
    assert c_bit.k_axes == ("k",)
    assert c_bit.active_flops == float(2 * 32 * 64 * 128)


def test_scan_affine_rank1_rank2_and_order_gating() -> None:
    # 1. Multi-slot affine Scan with rank-1 slot, rank-2 slot, and cross-slot linear coupling
    slot_r1 = StateSlot(
        name="S1",
        axes=(Axis("d0", 6), Axis("d1", 6)),
        dtype=DType.FP32,
        initial=ConstVal(0.0),
        transition=(
            Load("Decay", (ax("t"),)) * Prev("S1", (ax("d0"), ax("d1")))
            + Load("U1", (ax("t"), ax("d0"))) * Load("V1", (ax("t"), ax("d1")))
        ),
    )
    slot_r2 = StateSlot(
        name="S2",
        axes=(Axis("p0", 6), Axis("p1", 6)),
        dtype=DType.FP32,
        initial=ConstVal(0.0),
        transition=(
            Load("Decay", (ax("t"),)) * Prev("S2", (ax("p0"), ax("p1")))
            + Fold(
                axes=("r",),
                combine="sum",
                expr=Load("U2", (ax("t"), ax("p0"), ax("r"))) * Load("V2", (ax("t"), ax("r"), ax("p1"))),
            )
        ),
    )
    slot_full = StateSlot(
        name="SFull",
        axes=(Axis("f0", 4), Axis("f1", 4)),
        dtype=DType.FP32,
        initial=ConstVal(0.0),
        transition=Prev("SFull", (ax("f0"), ax("f1"))) + Load("FullDelta", (ax("t"), ax("f0"), ax("f1"))),
    )
    slot_nonlin = StateSlot(
        name="SNonLin",
        axes=(),
        dtype=DType.FP32,
        initial=ConstVal(0.0),
        transition=Unary("tanh", Prev("SNonLin") + Load("Decay", (ax("t"),))),
    )

    def _build_scan_spec(
        slots: Tuple[StateSlot, ...],
        order: str,
        numerics: NumericalContract,
    ) -> WorkloadSpec:
        first = slots[0]
        idx_zero = tuple(ConstInt(0) for _ in first.axes)
        return WorkloadSpec(
            name="scan_analysis_check",
            axes=(Axis("t", 16), Axis("r", 2)),
            tensors=(
                TensorView("Decay", (16,), DType.FP32, "input"),
                TensorView("U1", (16, 6), DType.FP32, "input"),
                TensorView("V1", (16, 6), DType.FP32, "input"),
                TensorView("U2", (16, 6, 2), DType.FP32, "input"),
                TensorView("V2", (16, 2, 6), DType.FP32, "input"),
                TensorView("FullDelta", (16, 4, 4), DType.FP32, "input"),
                TensorView("Out", (1,), DType.FP32, "output"),
            ),
            body=(
                LetBinding(
                    "rec",
                    Domain(()),
                    Scan(axis="t", slots=slots, emit="final", order=order),  # type: ignore[arg-type]
                ),
                StoreOutput("Out", (ConstInt(0),), StateAt("rec", first.name, 16, idx_zero), Domain(())),
            ),
            numerics=numerics,
        )

    # Associative + allow_reassociation=True -> reassociation_permitted=True, rank-1 & rank-2 detected!
    a_assoc = analyze_workload(
        _build_scan_spec((slot_r1, slot_r2), "associative_if_allowed", NumericalContract(allow_reassociation=True))
    )
    sc = a_assoc.scans[0]
    assert sc.is_affine_in_prev_state is True
    assert sc.has_low_rank_update is True
    assert sc.slot_update_ranks == {"S1": 1, "S2": 2}
    assert sc.max_update_rank == 2
    assert sc.slot_dependence_graph == {"S1": ("S1",), "S2": ("S2",)}
    assert sc.reassociation_permitted is True

    # Fixed order -> still affine & low-rank, but reassociation_permitted MUST be False!
    a_fixed = analyze_workload(
        _build_scan_spec((slot_r1, slot_r2), "fixed", NumericalContract(allow_reassociation=True))
    )
    assert a_fixed.scans[0].is_affine_in_prev_state is True
    assert a_fixed.scans[0].reassociation_permitted is False

    # allow_reassociation=False -> reassociation_permitted MUST be False even when associative_if_allowed!
    a_no_reassoc = analyze_workload(
        _build_scan_spec((slot_r1,), "associative_if_allowed", NumericalContract(allow_reassociation=False))
    )
    assert a_no_reassoc.scans[0].reassociation_permitted is False

    # Full unfactored 2D update -> affine=True, has_low_rank_update=False!
    a_full = analyze_workload(
        _build_scan_spec((slot_full,), "associative_if_allowed", NumericalContract())
    )
    assert a_full.scans[0].is_affine_in_prev_state is True
    assert a_full.scans[0].has_low_rank_update is False
    assert a_full.scans[0].slot_update_ranks == {"SFull": None}

    # Nonlinear transition tanh(Prev) -> is_affine_in_prev_state=False, reassociation_permitted=False!
    a_nl = analyze_workload(
        _build_scan_spec((slot_nonlin,), "associative_if_allowed", NumericalContract())
    )
    assert a_nl.scans[0].is_affine_in_prev_state is False
    assert a_nl.scans[0].reassociation_permitted is False


def test_online_monoid_detection_normalized_and_domain_mask_rejection() -> None:
    causal = AffinePredicate((("c", 1), ("r", -1)), 0)
    score_expr = Load("S", (ax("r"), ax("c"))) * ConstVal(0.25, DType.FP32)

    # 1. Normalized commutative (-m) + (0.25 * S) with inline exp inside sum AND weighted payload!
    spec_ok = WorkloadSpec(
        name="normalized_online_ok",
        axes=(Axis("r", 16), Axis("c", 16), Axis("d", 8)),
        tensors=(
            TensorView("S", (16, 16), DType.FP32, "input"),
            TensorView("V", (16, 8), DType.FP32, "input"),
            TensorView("O", (16, 8), DType.FP32, "output"),
        ),
        body=(
            LetBinding(
                "m_val",
                Domain(("r",)),
                Reduce("c", "max", score_expr, predicates=(causal,)),
            ),
            LetBinding(
                "l_val",
                Domain(("r",)),
                Reduce(
                    "c",
                    "sum",
                    Unary(
                        "exp",
                        (-Var("m_val", (ax("r"),))) + (ConstVal(0.25, DType.FP32) * Load("S", (ax("r"), ax("c")))),
                    ),
                    predicates=(causal,),
                ),
            ),
            StoreOutput(
                "O",
                (ax("r"), ax("d")),
                Reduce(
                    "c",
                    "sum",
                    (
                        Unary("exp", score_expr - Var("m_val", (ax("r"),)))
                        / Var("l_val", (ax("r"),))
                    )
                    * Load("V", (ax("c"), ax("d"))),
                    predicates=(causal,),
                ),
                Domain(("r", "d")),
            ),
        ),
        numerics=NumericalContract(),
    )
    res_ok = analyze_workload(spec_ok)
    assert len(res_ok.legal_online_chains) == 1
    ch = res_ok.legal_online_chains[0]
    assert ch.reduction_axis == "c"
    assert ch.domain_matched is True
    assert ch.mask_matched is True
    assert ch.payload_stmt_indices == (2,)

    # 2. Domain predicate mismatch (max is causal, sum omits causal predicate) -> REJECTED!
    spec_bad_dom = WorkloadSpec(
        name="online_bad_domain",
        axes=spec_ok.axes,
        tensors=spec_ok.tensors,
        body=(
            spec_ok.body[0],
            LetBinding(
                "l_val",
                Domain(("r",)),
                Reduce("c", "sum", Unary("exp", score_expr - Var("m_val", (ax("r"),)))),
            ),
            spec_ok.body[2],
        ),
        numerics=NumericalContract(),
    )
    res_bad_dom = analyze_workload(spec_bad_dom)
    assert len(res_bad_dom.online_chains) == 1
    assert res_bad_dom.online_chains[0].domain_matched is False
    assert res_bad_dom.online_chains[0].numerically_legal is False
    assert len(res_bad_dom.legal_online_chains) == 0

    # 3. Guard mask mismatch (max is masked by M > 0, sum is unmasked) -> REJECTED!
    mask_cond = Binary("lt", ConstVal(0, DType.INT32), Load("Mask", (ax("r"), ax("c"))))
    spec_bad_mask = WorkloadSpec(
        name="online_bad_mask",
        axes=(Axis("r", 8), Axis("c", 8)),
        tensors=(
            TensorView("S", (8, 8), DType.FP32, "input"),
            TensorView("Mask", (8, 8), DType.INT32, "input"),
            TensorView("Out", (8,), DType.FP32, "output"),
        ),
        body=(
            LetBinding(
                "m_val",
                Domain(("r",)),
                Reduce("c", "max", Guard(mask_cond, Load("S", (ax("r"), ax("c"))), ConstVal(float("-inf")))),
            ),
            LetBinding(
                "l_val",
                Domain(("r",)),
                Reduce("c", "sum", Unary("exp", Load("S", (ax("r"), ax("c"))) - Var("m_val", (ax("r"),)))),
            ),
            StoreOutput("Out", (ax("r"),), Var("l_val", (ax("r"),)), Domain(("r",))),
        ),
        numerics=NumericalContract(),
    )
    res_bad_mask = analyze_workload(spec_bad_mask)
    assert len(res_bad_mask.online_chains) == 1
    assert res_bad_mask.online_chains[0].mask_matched is False
    assert res_bad_mask.online_chains[0].numerically_legal is False
    assert len(res_bad_mask.legal_online_chains) == 0


def test_distributed_ownership_mismatch_and_incidence_skew() -> None:
    # Sharded k-reduction written directly into tensor claiming replicated_over=("tp",)
    spec_mm = WorkloadSpec(
        name="unreduced_sharded_k",
        axes=(Axis("m", 16), Axis("n", 16), Axis("k", 32)),
        tensors=(
            TensorView(
                "A",
                (16, 32),
                DType.FP32,
                "input",
                ownership=Ownership(sharding=(None, "tp")),
            ),
            TensorView(
                "B",
                (32, 16),
                DType.FP32,
                "input",
                ownership=Ownership(sharding=("tp", None)),
            ),
            TensorView(
                "C",
                (16, 16),
                DType.FP32,
                "output",
                ownership=Ownership(sharding=(None, None), replicated_over=("tp",)),
            ),
            TensorView("CommIn", (64, 8), DType.FP16, "input"),
            TensorView("CommOut", (64, 8), DType.FP16, "output"),
        ),
        body=(
            StoreOutput(
                "C",
                (ax("m"), ax("n")),
                Reduce("k", "sum", Load("A", (ax("m"), ax("k"))) * Load("B", (ax("k"), ax("n")))),
                Domain(("m", "n")),
            ),
            Collective("alltoall", "CommIn", "CommOut", mesh_axis="tp"),
        ),
        numerics=NumericalContract(),
        mesh=LogicalMesh((("tp", 4),)),
    )
    mismatches = analyze_ownership_mismatches(spec_mm)
    assert len(mismatches) == 1
    assert mismatches[0].mismatch_kind == "partial_reduction_unreduced"
    assert mismatches[0].mesh_axis == "tp"
    assert "allreduce" in mismatches[0].implied_collectives

    # Skewed destination incidence where all tokens route to rank 0!
    skewed_binding = WorkloadBinding(
        token_destination_incidence={tok: (0,) for tok in range(16)}
    )
    analyzed = analyze_workload(spec_mm, binding=skewed_binding)
    assert len(analyzed.collectives) == 1
    assert analyzed.collectives[0].destination_skew_ratio == pytest.approx(4.0)
    assert analyzed.collectives[0].remote_peer_fraction == pytest.approx(0.75)


def test_alpha_renaming_canonical_invariance_across_complex_workload() -> None:
    """Verify renaming ALL axes (anti-alphabetically!), tensors, vars, slots, and mesh axes preserves canonical AnalyzedWorkload."""
    seg_s = SegmentedAxis("a_seg", ("a_batch",), 0, 16, static_upper_bound=16)
    slot_mat = StateSlot(
        name="a_slot_m",
        axes=(Axis("a_d0", 4), Axis("a_d1", 4)),
        dtype=DType.FP32,
        initial=ConstVal(0.0),
        transition=(
            Load("A_Decay", (ax("a_batch"), ax("a_seg"))) * Prev("a_slot_m", (ax("a_d0"), ax("a_d1")))
            + Load("B_U", (ax("a_batch"), ax("a_seg"), ax("a_d0")))
            * Load("C_V", (ax("a_batch"), ax("a_seg"), ax("a_d1")))
        ),
    )
    spec = WorkloadSpec(
        name="orig_workload",
        axes=(Axis("a_batch", 4), seg_s, Axis("b_row", 8), Axis("c_col", 8), Axis("d_red", 8)),
        tensors=(
            TensorView("A_Decay", (4, 16), DType.FP32, "input"),
            TensorView("B_U", (4, 16, 4), DType.FP32, "input"),
            TensorView("C_V", (4, 16, 4), DType.FP32, "input"),
            TensorView("D_Lhs", (8, 8), DType.FP32, "input"),
            TensorView("E_Rhs", (8, 8), DType.FP32, "input"),
            TensorView("F_ScanOut", (4, 4, 4), DType.FP32, "output"),
            TensorView("G_ProdOut", (8, 8), DType.FP32, "output"),
        ),
        body=(
            LetBinding(
                name="let_scan",
                domain=Domain(("a_batch",)),
                expr=Scan(axis="a_seg", slots=(slot_mat,), emit="final", order="associative_if_allowed"),
            ),
            StoreOutput(
                "F_ScanOut",
                (ax("a_batch"), ax("b_row") % 4, ax("c_col") % 4),
                StateAt(
                    "let_scan",
                    "a_slot_m",
                    ConstInt(0),
                    (ax("a_batch"), ax("b_row") % 4, ax("c_col") % 4),
                ),
                Domain(("a_batch", "b_row", "c_col")),
            ),
            LetBinding(
                name="let_max",
                domain=Domain(("b_row",)),
                expr=Reduce("d_red", "max", Load("D_Lhs", (ax("b_row"), ax("d_red")))),
            ),
            LetBinding(
                name="let_sum",
                domain=Domain(("b_row",)),
                expr=Reduce(
                    "d_red",
                    "sum",
                    Unary("exp", Load("D_Lhs", (ax("b_row"), ax("d_red"))) - Var("let_max", (ax("b_row"),))),
                ),
            ),
            StoreOutput(
                "G_ProdOut",
                (ax("b_row"), ax("c_col")),
                Reduce(
                    "d_red",
                    "sum",
                    (
                        Unary("exp", Load("D_Lhs", (ax("b_row"), ax("d_red"))) - Var("let_max", (ax("b_row"),)))
                        / Var("let_sum", (ax("b_row"),))
                    )
                    * Load("E_Rhs", (ax("d_red"), ax("c_col"))),
                ),
                Domain(("b_row", "c_col")),
            ),
        ),
        numerics=NumericalContract(),
        mesh=LogicalMesh((("m_axis", 2),)),
    )
    binding = WorkloadBinding(segment_lengths={"a_seg": (0, 3, 0, 5)})

    # Deliberately invert alphabetical ordering of every axis, tensor, var, and slot!
    axis_map: Dict[str, str] = {
        "a_batch": "zz_ax9",
        "a_seg": "yy_ax8",
        "b_row": "xx_ax7",
        "c_col": "ww_ax6",
        "d_red": "aa_ax1",
        "a_d0": "zz_slot1",
        "a_d1": "aa_slot0",
    }
    tensor_map: Dict[str, str] = {
        "A_Decay": "T_99",
        "B_U": "T_88",
        "C_V": "T_77",
        "D_Lhs": "T_66",
        "E_Rhs": "T_55",
        "F_ScanOut": "T_22",
        "G_ProdOut": "T_11",
    }
    var_map: Dict[str, str] = {
        "let_scan": "v_zzz",
        "let_max": "v_mmm",
        "let_sum": "v_aaa",
    }
    slot_map: Dict[str, str] = {"a_slot_m": "z_renamed_slot"}
    mesh_map: Dict[str, str] = {"m_axis": "z_mesh"}

    renamed_spec = alpha_rename_workload(
        spec,
        axis_map=axis_map,
        tensor_map=tensor_map,
        var_map=var_map,
        slot_map=slot_map,
        mesh_axis_map=mesh_map,
        new_name="completely_renamed_alpha_spec",
    )
    renamed_binding = alpha_rename_binding(binding, axis_map=axis_map)

    a_orig: AnalyzedWorkload = analyze_workload(spec, binding=binding)
    a_ren: AnalyzedWorkload = analyze_workload(renamed_spec, binding=renamed_binding)

    assert a_orig.canonical_structure() == a_ren.canonical_structure()
    assert a_orig.compulsory_read_bits == a_ren.compulsory_read_bits
    assert a_orig.compulsory_write_bits == a_ren.compulsory_write_bits
    assert a_orig.total_logical_op_counts == a_ren.total_logical_op_counts

    # Also verify bitwise-identical numerical execution before and after alpha-renaming!
    rng = np.random.default_rng(77)
    orig_inputs = {
        "A_Decay": rng.standard_normal((4, 16)).astype(np.float32),
        "B_U": rng.standard_normal((4, 16, 4)).astype(np.float32),
        "C_V": rng.standard_normal((4, 16, 4)).astype(np.float32),
        "D_Lhs": rng.standard_normal((8, 8)).astype(np.float32),
        "E_Rhs": rng.standard_normal((8, 8)).astype(np.float32),
    }
    ren_inputs = {tensor_map[k]: v for k, v in orig_inputs.items()}
    out_orig = evaluate_workload(spec, orig_inputs, binding=binding)
    out_ren = evaluate_workload(renamed_spec, ren_inputs, binding=renamed_binding)
    np.testing.assert_array_equal(out_orig["F_ScanOut"], out_ren[tensor_map["F_ScanOut"]])
    np.testing.assert_array_equal(out_orig["G_ProdOut"], out_ren[tensor_map["G_ProdOut"]])


def test_delta_rule_and_shift_register_scans_and_v2i_rounding_clamping() -> None:
    # 1. Generalized delta-rule linear state transition:
    #    S_t[i, j] = gamma_t * S_{t-1}[i, j] + k_t[i] * (v_t[j] - sum_m k_t[m] * S_{t-1}[m, j])
    T, D = 5, 4
    proj = Fold(
        axes=("m",),
        combine="sum",
        expr=Load("K", (ax("t"), ax("m"))) * Prev("S", (ax("m"), ax("j"))),
    )
    delta_slot = StateSlot(
        name="S",
        axes=(Axis("i", D), Axis("j", D)),
        dtype=DType.FP64,
        initial=ConstVal(0.0, DType.FP64),
        transition=(
            Load("G", (ax("t"),)) * Prev("S", (ax("i"), ax("j")))
            + Load("K", (ax("t"), ax("i"))) * (Load("V", (ax("t"), ax("j"))) - proj)
        ),
    )
    # 2. Shift-register state slot: buf_t[w] = Prev("buf", (w - 1,)) if w > 0 else X[t]
    W = 4
    w_gt_0 = Binary("lt", ConstVal(0, DType.INT32), IndexToValue(ax("w"), DType.INT32))
    shift_slot = StateSlot(
        name="buf",
        axes=(Axis("w", W),),
        dtype=DType.FP64,
        initial=ConstVal(0.0, DType.FP64),
        transition=Guard(w_gt_0, Prev("buf", (ax("w") - 1,)), Load("X", (ax("t"),))),
    )
    spec = WorkloadSpec(
        name="delta_and_shift_scan",
        axes=(Axis("t", T), Axis("m", D), Axis("oi", D), Axis("oj", D), Axis("ow", W)),
        tensors=(
            TensorView("G", (T,), DType.FP64, "input"),
            TensorView("K", (T, D), DType.FP64, "input"),
            TensorView("V", (T, D), DType.FP64, "input"),
            TensorView("X", (T,), DType.FP64, "input"),
            TensorView("OutS", (D, D), DType.FP64, "output"),
            TensorView("OutBuf", (W,), DType.FP64, "output"),
        ),
        body=(
            LetBinding(
                "rec",
                Domain(()),
                Scan(axis="t", slots=(delta_slot, shift_slot), emit="final", order="associative_if_allowed"),
            ),
            StoreOutput("OutS", (ax("oi"), ax("oj")), StateAt("rec", "S", T, (ax("oi"), ax("oj"))), Domain(("oi", "oj"))),
            StoreOutput("OutBuf", (ax("ow"),), StateAt("rec", "buf", T, (ax("ow"),)), Domain(("ow",))),
        ),
        numerics=NumericalContract(accum_dtype=DType.FP64),
    )

    analyzed = analyze_workload(spec)
    sc = analyzed.scans[0]
    assert sc.is_affine_in_prev_state is True
    assert sc.has_low_rank_update is True
    assert sc.slot_update_ranks["S"] == 1
    assert sc.reassociation_permitted is True

    rng = np.random.default_rng(999)
    g = rng.uniform(0.5, 1.0, size=(T,))
    k = rng.standard_normal((T, D)) * 0.25
    v = rng.standard_normal((T, D))
    x = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float64)
    outs = evaluate_workload(spec, {"G": g, "K": k, "V": v, "X": x})

    s_ref = np.zeros((D, D), dtype=np.float64)
    for t in range(T):
        s_ref = g[t] * s_ref + np.outer(k[t], v[t] - k[t] @ s_ref)
    np.testing.assert_allclose(outs["OutS"], s_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(outs["OutBuf"], np.array([50.0, 40.0, 30.0, 20.0], dtype=np.float64))

    # 3. ValueToIndex rounding modes (floor vs trunc vs round on negative & huge finite floats + clamping)
    v_in = Load("RawF", (ax("i"),))
    spec_round = WorkloadSpec(
        name="v2i_modes",
        axes=(Axis("i", 4),),
        tensors=(
            TensorView("RawF", (4,), DType.FP64, "input"),
            TensorView("FloorIdx", (4,), DType.INT32, "output"),
            TensorView("TruncIdx", (4,), DType.INT32, "output"),
            TensorView("RoundIdx", (4,), DType.INT32, "output"),
        ),
        body=(
            StoreOutput(
                "FloorIdx",
                (ax("i"),),
                IndexToValue(ValueToIndex(v_in, "floor", -10, 10), DType.INT32),
                Domain(("i",)),
            ),
            StoreOutput(
                "TruncIdx",
                (ax("i"),),
                IndexToValue(ValueToIndex(v_in, "trunc", -10, 10), DType.INT32),
                Domain(("i",)),
            ),
            StoreOutput(
                "RoundIdx",
                (ax("i"),),
                IndexToValue(ValueToIndex(v_in, "round", -10, 10), DType.INT32),
                Domain(("i",)),
            ),
        ),
        numerics=NumericalContract(),
    )
    r_outs = evaluate_workload(
        spec_round, {"RawF": np.array([-0.3, -1.7, 1e200, -1e200], dtype=np.float64)}
    )
    np.testing.assert_array_equal(r_outs["FloorIdx"], np.array([-1, -2, 10, -10], dtype=np.int32))
    np.testing.assert_array_equal(r_outs["TruncIdx"], np.array([0, -1, 10, -10], dtype=np.int32))
    np.testing.assert_array_equal(r_outs["RoundIdx"], np.array([0, -2, 10, -10], dtype=np.int32))

