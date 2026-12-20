"""Gate-2 Architectural & Lexical Purity Suite (G2.1 Lexical + G2.2 Interface + Mutation Rejection).

Enforces the Permanent Architectural Charter across `src/gpu_perf_sim/{spec, analysis, strategy, search, op_sim, composition}/`:
  - G2.1: Token-aware lexical purity (zero operator-name templates, zero model-name hooks, zero vendor/chip/runtime
    tokens in identifiers, attributes, imports, string literals, and docstrings), zero forbidden package imports,
    and zero whole-workload statement-count dispatchers (`if len(workload.statements) == 4:`).
  - G2.2: Interface purity on `strategy/transforms.py` (never imports or references `WorkloadSpec`,
    `HardwareProfile`, `ProgramPlan`, or `KernelPlan`).
  - Deliberate mutation tests in `tmp_path` proving 100% detection of injected violations and 0% false positives
    on substrings inside ordinary words (e.g. `"rope"` inside `"property"`).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_GPU_PERF_SIM = PROJECT_ROOT / "src" / "gpu_perf_sim"

GATE2_PACKAGE_NAMES: Tuple[str, ...] = (
    "spec",
    "analysis",
    "strategy",
    "search",
    "op_sim",
    "composition",
)

FORBIDDEN_IMPORT_ROOTS: Tuple[str, ...] = (
    "c550_machine_opt",
    "perf_modeler",
    "torch",
    "vllm",
    "triton",
    "flash_attn",
    "hw_probe",
    "validation",
)

# Strictly forbidden across ALL Gate-2 packages with ZERO transitional allowance anywhere.
FORBIDDEN_STRICT_ZERO_TOKENS: Tuple[str, ...] = (
    # Vendor / chip / ISA / SDK / library names
    "c550",
    "c600",
    "h100",
    "mi300",
    "bsm_direct",
    "async_bsm_128b",
    "xcore1000",
    "maca",
    "cuda",
    "rocm",
    "mcblas",
    "cublas",
    "rocblas",
    "mccl",
    "nccl",
    "rccl",
    # Model / framework / closed-operator-template names
    "vllm",
    "qwen",
    "dit",
    "vit",
    "mamba",
    "rope",
    "flash_attn",
    "flashattention",
    "gdn",
    "mla",
    "conv",
    "conv1d",
    "conv2d",
    "conv3d",
    "deformable",
    "w4a16",
    "fp8_gemm",
    "adaln",
    "rmsnorm",
    "layernorm",
    "groupnorm",
    "softmax",
    "gqa",
    "swiglu",
    "geglu",
    "topk",
    "im2col",
)

# Operator-family tokens: strictly ZERO across spec/, analysis/, strategy/, search/, and core op_sim/,
# with ratcheted # TODO(R2/R5) transitional line caps ONLY on pre-existing lines in bounds.py & fabric.py.
FORBIDDEN_OPERATOR_FAMILY_TOKENS: Tuple[str, ...] = (
    "gemm",
    "gemv",
    "attention",
    "attn",
    "moe",
    "moe_combine",
    "moe_dispatch",
    "grouped_gemm",
    "quantized_gemm",
    "gather_norm",
    "norm_fused",
    "elementwise_fused",
)

ALL_FORBIDDEN_LEXICAL_TOKENS: Set[str] = set(FORBIDDEN_STRICT_ZERO_TOKENS) | set(
    FORBIDDEN_OPERATOR_FAMILY_TOKENS
)

# Pre-existing transitional operator-family line caps slated for R5 (`fabric.py`) removal.
# Ratcheted `<= cap` so ZERO new violations can enter today and cleaning to 0 in R5 passes seamlessly.
TRANSITIONAL_OPERATOR_TOKEN_LINE_CAPS: Dict[str, int] = {
    # TODO(R5): replace legacy MoE/TP-GEMM fabric pattern literals with generic Stage-2 composition (ratchet -> 0)
    "src/gpu_perf_sim/op_sim/fabric.py": 32,
}

# G2.2 forbidden coupling symbols in `strategy/transforms.py`
G2_2_FORBIDDEN_TRANSFORMS_SYMBOLS: Set[str] = {
    "WorkloadSpec",
    "HardwareProfile",
    "ProgramPlan",
    "KernelPlan",
}

_CAMEL_LOWER_TO_UPPER_RE = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_ACRONYM_TO_WORD_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_NON_IDENT_RE = re.compile(r"[^A-Za-z0-9_]+")


def extract_lexical_tokens(text: str) -> Set[str]:
    """Split text into normalized atomic words and 2/3-gram snake/camel compounds without substring false positives.

    Examples:
      - `"property"` -> `{"property"}` (`"rope"` is NOT extracted!)
      - `"rope_scatter"` -> includes `"rope"`, `"rope_scatter"`
      - `"FlashAttention"` -> includes `"flash"`, `"attention"`, `"flashattention"`, `"flash_attention"`
      - `"lower_conv3d"` / `"Conv2D"` -> includes `"conv3d"`, `"conv2d"`
      - `"RMSNorm"` / `"AdaLN"` / `"DiTBlock"` / `"applyRoPE"` -> includes `"rmsnorm"`, `"adaln"`, `"dit"`, `"rope"`
    """
    tokens: Set[str] = set()
    for ident in _NON_IDENT_RE.split(text):
        if not ident:
            continue
        ident_low = ident.lower()
        tokens.add(ident_low)

        raw_parts = [p for p in ident.split("_") if p]
        atomic_words: List[str] = []
        for part in raw_parts:
            tokens.add(part.lower())
            s1 = _CAMEL_ACRONYM_TO_WORD_RE.sub(r"\1_\2", part)
            s2 = _CAMEL_LOWER_TO_UPPER_RE.sub(r"\1_\2", s1)
            for sub in s2.split("_"):
                if sub:
                    w = sub.lower()
                    tokens.add(w)
                    atomic_words.append(w)

        n = len(atomic_words)
        for i in range(n - 1):
            w0, w1 = atomic_words[i], atomic_words[i + 1]
            tokens.add(f"{w0}{w1}")
            tokens.add(f"{w0}_{w1}")
        for i in range(n - 2):
            w0, w1, w2 = atomic_words[i], atomic_words[i + 1], atomic_words[i + 2]
            tokens.add(f"{w0}{w1}{w2}")
            tokens.add(f"{w0}_{w1}_{w2}")

    return tokens


def _matches_import_root(module_name: str, forbidden_roots: Sequence[str]) -> Optional[str]:
    parts = [p for p in module_name.split(".") if p]
    for root in forbidden_roots:
        if root in parts or module_name == root or module_name.startswith(f"{root}."):
            return root
    return None


def scan_forbidden_imports(
    source: str,
    file_label: str,
    forbidden_roots: Sequence[str] = FORBIDDEN_IMPORT_ROOTS,
) -> List[str]:
    """Check AST for direct or dynamic (`__import__` / `import_module`) imports of forbidden packages."""
    tree = ast.parse(source, filename=file_label)
    violations: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                hit = _matches_import_root(alias.name, forbidden_roots)
                if hit is not None:
                    violations.append(
                        f"{file_label}:{node.lineno} forbidden import {hit!r} via `import {alias.name}`"
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            hit = _matches_import_root(mod, forbidden_roots)
            if hit is not None:
                violations.append(
                    f"{file_label}:{node.lineno} forbidden import {hit!r} via `from {mod} import ...`"
                )
            for alias in node.names:
                combined = f"{mod}.{alias.name}".strip(".")
                hit_alias = _matches_import_root(combined, forbidden_roots)
                if hit_alias is not None and hit is None:
                    violations.append(
                        f"{file_label}:{node.lineno} forbidden import {hit_alias!r} via `{combined}`"
                    )
        elif isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            if fn_name in {"__import__", "import_module"} and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    hit = _matches_import_root(arg0.value, forbidden_roots)
                    if hit is not None:
                        violations.append(
                            f"{file_label}:{node.lineno} forbidden dynamic import {hit!r} via `{fn_name}({arg0.value!r})`"
                        )

    return violations


def scan_lexical_tokens(
    source: str,
    file_label: str,
    forbidden_tokens: Set[str],
) -> List[Tuple[int, Set[str], str]]:
    """Scan AST identifiers, definitions, attributes, imports, string literals, and docstrings for forbidden tokens."""
    tree = ast.parse(source, filename=file_label)
    hits_by_line: Dict[int, Tuple[Set[str], str]] = {}

    def _record(text: Optional[str], lineno: int, context: str) -> None:
        if not text:
            return
        extracted = extract_lexical_tokens(text)
        matched = extracted & forbidden_tokens
        if matched:
            if lineno in hits_by_line:
                prev_toks, prev_ctx = hits_by_line[lineno]
                hits_by_line[lineno] = (prev_toks | matched, prev_ctx)
            else:
                snippet = text.strip().splitlines()[0][:80]
                hits_by_line[lineno] = (set(matched), f"{context} ({snippet!r})")

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 1)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _record(node.name, lineno, "definition")
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                all_args = (
                    list(node.args.posonlyargs)
                    + list(node.args.args)
                    + list(node.args.kwonlyargs)
                    + ([node.args.vararg] if node.args.vararg else [])
                    + ([node.args.kwarg] if node.args.kwarg else [])
                )
                for a in all_args:
                    _record(a.arg, getattr(a, "lineno", lineno), "argument")
        elif isinstance(node, ast.Name):
            _record(node.id, lineno, "identifier")
        elif isinstance(node, ast.Attribute):
            _record(node.attr, lineno, "attribute")
        elif isinstance(node, ast.keyword) and node.arg:
            _record(node.arg, lineno, "keyword_arg")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                _record(alias.name, lineno, "import")
                if alias.asname:
                    _record(alias.asname, lineno, "import_alias")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                _record(node.module, lineno, "import_from")
            for alias in node.names:
                _record(alias.name, lineno, "import_symbol")
                if alias.asname:
                    _record(alias.asname, lineno, "import_alias")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            _record(node.value, lineno, "string/docstring")

    return [
        (ln, hits_by_line[ln][0], hits_by_line[ln][1])
        for ln in sorted(hits_by_line)
    ]


_STATEMENT_LIST_ATTR_OR_NAMES: Set[str] = {
    "statements",
    "body",
    "stmts",
}

_STATEMENT_COUNT_ATTR_OR_NAMES: Set[str] = {
    "num_statements",
    "statement_count",
}


def _unwrap_seq_conversion_call(expr: ast.AST) -> ast.AST:
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id in {"tuple", "list"}
        and len(expr.args) == 1
    ):
        return expr.args[0]
    return expr


def _is_statement_list_expr(
    expr: ast.AST,
    alias_list_names: Set[str] = set(),
) -> bool:
    target = _unwrap_seq_conversion_call(expr)
    if isinstance(target, ast.Attribute) and target.attr in _STATEMENT_LIST_ATTR_OR_NAMES:
        return True
    if isinstance(target, ast.Name) and (
        target.id in _STATEMENT_LIST_ATTR_OR_NAMES or target.id in alias_list_names
    ):
        return True
    return False


def _is_statements_len_expr(
    expr: ast.AST,
    alias_list_names: Set[str] = set(),
    alias_count_names: Set[str] = set(),
) -> bool:
    """Return True if `expr` checks statement-list length (`len(spec.body)`, `len(stmts)`, `*.num_statements`, etc.)."""
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Name) and expr.func.id == "len" and len(expr.args) == 1:
            if _is_statement_list_expr(expr.args[0], alias_list_names):
                return True
    if isinstance(expr, ast.Attribute) and expr.attr in _STATEMENT_COUNT_ATTR_OR_NAMES:
        return True
    if isinstance(expr, ast.Name) and (
        expr.id in _STATEMENT_COUNT_ATTR_OR_NAMES or expr.id in alias_count_names
    ):
        return True
    return False


def _extract_multi_statement_int_literals(expr: ast.AST) -> List[int]:
    """Extract integer constants >= 2 (multi-statement template signatures) from a comparison operand."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, int) and not isinstance(expr.value, bool):
        return [expr.value] if expr.value >= 2 else []
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        vals: List[int] = []
        for elt in expr.elts:
            vals.extend(_extract_multi_statement_int_literals(elt))
        return vals
    return []


def _iter_scope_nodes_without_nested_functions(scope_root: ast.AST) -> Iterable[ast.AST]:
    stack: List[ast.AST] = [scope_root]
    while stack:
        cur = stack.pop()
        yield cur
        for child in ast.iter_child_nodes(cur):
            if child is not scope_root and isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            stack.append(child)


def scan_statement_count_dispatch(source: str, file_label: str) -> List[str]:
    """Detect stealth AST-shape dispatchers such as `if len(spec.body) == 4:` or `if len(workload.statements) == 4:`."""
    tree = ast.parse(source, filename=file_label)
    violations: List[str] = []

    scopes: List[ast.AST] = [tree]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scopes.append(node)

    for scope in scopes:
        scope_nodes = list(_iter_scope_nodes_without_nested_functions(scope))
        alias_lists: Set[str] = set()
        alias_counts: Set[str] = set()
        changed = True
        while changed:
            changed = False
            for node in scope_nodes:
                val_expr: Optional[ast.AST] = None
                tgt_name: Optional[str] = None
                if (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                ):
                    tgt_name = node.targets[0].id
                    val_expr = node.value
                elif (
                    isinstance(node, ast.AnnAssign)
                    and isinstance(node.target, ast.Name)
                    and node.value is not None
                ):
                    tgt_name = node.target.id
                    val_expr = node.value
                if tgt_name is not None and val_expr is not None:
                    if tgt_name not in alias_lists and _is_statement_list_expr(val_expr, alias_lists):
                        alias_lists.add(tgt_name)
                        changed = True
                    elif tgt_name not in alias_counts and _is_statements_len_expr(
                        val_expr, alias_lists, alias_counts
                    ):
                        alias_counts.add(tgt_name)
                        changed = True

        for node in scope_nodes:
            if isinstance(node, ast.Compare):
                operands = [node.left] + list(node.comparators)
                has_stmt_len = any(
                    _is_statements_len_expr(op, alias_lists, alias_counts) for op in operands
                )
                if has_stmt_len:
                    bad_ints: List[int] = []
                    for op in operands:
                        bad_ints.extend(_extract_multi_statement_int_literals(op))
                    if bad_ints:
                        violations.append(
                            f"{file_label}:{node.lineno} forbidden statement-count template dispatch against {bad_ints}"
                        )
            elif isinstance(node, ast.Match) and _is_statements_len_expr(
                node.subject, alias_lists, alias_counts
            ):
                for case in node.cases:
                    pat = case.pattern
                    if isinstance(pat, ast.MatchValue):
                        bad_ints = _extract_multi_statement_int_literals(pat.value)
                        if bad_ints:
                            violations.append(
                                f"{file_label}:{getattr(pat, 'lineno', node.lineno)} "
                                f"forbidden match-case statement-count dispatch against {bad_ints}"
                            )

    return violations


def scan_g2_2_transforms_interface_purity(
    source: str,
    file_label: str,
    forbidden_symbols: Set[str] = G2_2_FORBIDDEN_TRANSFORMS_SYMBOLS,
) -> List[str]:
    """G2.2: Verify `strategy/transforms.py` never imports or references forbidden boundary types."""
    tree = ast.parse(source, filename=file_label)
    violations: List[str] = []

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 1)
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in forbidden_symbols:
                    violations.append(
                        f"{file_label}:{lineno} G2.2 violation: imports forbidden symbol {alias.name!r}"
                    )
        elif isinstance(node, ast.Name) and node.id in forbidden_symbols:
            violations.append(
                f"{file_label}:{lineno} G2.2 violation: references forbidden symbol {node.id!r}"
            )
        elif isinstance(node, ast.Attribute) and node.attr in forbidden_symbols:
            violations.append(
                f"{file_label}:{lineno} G2.2 violation: accesses forbidden attribute {node.attr!r}"
            )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Catch stringified forward type annotations (e.g. `plan: "ProgramPlan"`)
            ident_parts = set(_NON_IDENT_RE.split(node.value))
            hit_syms = ident_parts & forbidden_symbols
            if hit_syms:
                violations.append(
                    f"{file_label}:{lineno} G2.2 violation: references forbidden symbol {sorted(hit_syms)} in string"
                )

    return violations


def iter_gate2_python_files(src_root: Path = SRC_GPU_PERF_SIM) -> List[Path]:
    """Collect all `.py` files across existing Gate-2 packages `{spec, analysis, strategy, search, op_sim, composition}`."""
    files: List[Path] = []
    for pkg in GATE2_PACKAGE_NAMES:
        pkg_dir = src_root / pkg
        if pkg_dir.is_dir():
            files.extend(sorted(pkg_dir.rglob("*.py")))
    return files


def scan_directory_tree_gate2(
    root_dir: Path,
    package_root: Path,
    transitional_caps: Optional[Mapping[str, int]] = None,
) -> List[str]:
    """Run full Gate-2 (G2.1 + G2.2) purity checks over a package tree and return all violation strings."""
    caps = dict(transitional_caps or {})
    py_files = iter_gate2_python_files(package_root)
    violations: List[str] = []

    strict_zero_set = set(FORBIDDEN_STRICT_ZERO_TOKENS)
    op_family_set = set(FORBIDDEN_OPERATOR_FAMILY_TOKENS)

    for py_path in py_files:
        rel = py_path.relative_to(root_dir).as_posix()
        src = py_path.read_text(encoding="utf-8")

        # 1. Forbidden package imports
        violations.extend(scan_forbidden_imports(src, rel))

        # 2. Forbidden whole-workload statement-count dispatchers
        violations.extend(scan_statement_count_dispatch(src, rel))

        # 3. Strict-zero vendor / chip / model / closed-template lexical tokens
        strict_hits = scan_lexical_tokens(src, rel, strict_zero_set)
        for lineno, matched, ctx in strict_hits:
            violations.append(
                f"{rel}:{lineno} forbidden token(s) {sorted(matched)} in {ctx}"
            )

        # 4. Operator-family tokens (0 everywhere except ratcheted transitional caps on bounds.py & fabric.py)
        fam_hits = scan_lexical_tokens(src, rel, op_family_set)
        allowed_cap = caps.get(rel, 0)
        if len(fam_hits) > allowed_cap:
            for lineno, matched, ctx in fam_hits:
                violations.append(
                    f"{rel}:{lineno} forbidden operator-family token(s) {sorted(matched)} in {ctx} "
                    f"(file count {len(fam_hits)} exceeds transitional cap {allowed_cap})"
                )

        # 5. G2.2 Interface purity on `strategy/transforms.py`
        if py_path.name == "transforms.py" and py_path.parent.name == "strategy":
            violations.extend(scan_g2_2_transforms_interface_purity(src, rel))

    return violations


def test_closed_op_sim_operators_package_is_deleted() -> None:
    """Confirm closed 11-family `op_sim/operators/` template package no longer exists."""
    assert not (SRC_GPU_PERF_SIM / "op_sim" / "operators").exists()


def test_g2_1_and_g2_2_live_codebase_purity() -> None:
    """Run G2.1 + G2.2 across all existing packages in `src/gpu_perf_sim/{spec, analysis, strategy, search, op_sim, composition}`."""
    py_files = iter_gate2_python_files(SRC_GPU_PERF_SIM)
    assert len(py_files) >= 10, f"Expected >= 10 Python files under Gate-2 packages, found {len(py_files)}"

    # Verify core op_sim files explicitly have 0 transitional allowance
    zero_cap_core = (
        "src/gpu_perf_sim/op_sim/specs.py",
        "src/gpu_perf_sim/op_sim/predict.py",
        "src/gpu_perf_sim/op_sim/plans.py",
        "src/gpu_perf_sim/op_sim/memory.py",
        "src/gpu_perf_sim/op_sim/compute.py",
        "src/gpu_perf_sim/op_sim/scheduler.py",
        "src/gpu_perf_sim/op_sim/residency.py",
        "src/gpu_perf_sim/op_sim/profile.py",
    )
    for rel_core in zero_cap_core:
        assert rel_core not in TRANSITIONAL_OPERATOR_TOKEN_LINE_CAPS
        assert (PROJECT_ROOT / rel_core).is_file()

    violations = scan_directory_tree_gate2(
        PROJECT_ROOT,
        SRC_GPU_PERF_SIM,
        transitional_caps=TRANSITIONAL_OPERATOR_TOKEN_LINE_CAPS,
    )
    assert not violations, "Gate-2 purity violations detected:\n" + "\n".join(violations)


def test_token_boundary_splitting_avoids_false_positives_and_catches_camel_snake() -> None:
    """Verify `"rope"` inside `"property"` is NOT flagged while camelCase and snake_case tokens ARE caught."""
    clean_code = '''
"""Generic affine reduction and tensor property analyzer."""

class TensorProperty:
    @property
    def edit_condition(self) -> int:
        """Audit and convert index domain without visit side effects."""
        if len(self.statements) == 0:
            return 0
        if len(self.statements) == 1:
            return 1
        return 2
'''
    assert scan_lexical_tokens(clean_code, "clean.py", ALL_FORBIDDEN_LEXICAL_TOKENS) == []
    assert scan_statement_count_dispatch(clean_code, "clean.py") == []

    must_catch_samples = [
        "rope_scatter",
        "applyRoPE",
        "FlashAttention",
        "flash_attn",
        "gdn_prefill",
        "mla_absorbed",
        "conv3d",
        "Conv2D",
        "deformable_gather",
        "vit_block",
        "ViTPatch",
        "mamba_scan",
        "w4a16",
        "W4A16Linear",
        "fp8_gemm",
        "adaln_zero",
        "AdaLN",
        "gemm_tile",
        "rmsnorm",
        "RMSNorm",
        "layernorm",
        "groupnorm",
        "softmax_online",
        "attention_score",
        "gqa_ratio",
        "moe_router",
        "swiglu",
        "SwiGLU",
        "geglu",
        "topk_select",
        "TopK",
        "im2col",
        "Im2Col",
        "mcblas",
        "mccl",
        "vllm",
        "qwen",
        "dit_block",
        "DiT",
        "c550",
        "c600",
        "h100",
        "mi300",
        "bsm_direct",
        "xcore1000",
        "maca",
        "cuda",
        "rocm",
    ]
    for sample in must_catch_samples:
        extracted = extract_lexical_tokens(sample)
        assert extracted & ALL_FORBIDDEN_LEXICAL_TOKENS, (
            f"Token scanner failed to catch forbidden sample {sample!r}; extracted={sorted(extracted)}"
        )


def test_deliberate_mutation_rejection_in_tmp_path(tmp_path: Path) -> None:
    """Inject synthetic violations (a)-(e) into a temporary Gate-2 package tree and assert 100% detection."""
    pkg_root = tmp_path / "src" / "gpu_perf_sim"
    for pkg in GATE2_PACKAGE_NAMES:
        (pkg_root / pkg).mkdir(parents=True, exist_ok=True)
        (pkg_root / pkg / "__init__.py").write_text('"""Clean module."""\n', encoding="utf-8")

    # Baseline clean tree passes with 0 violations
    assert scan_directory_tree_gate2(tmp_path, pkg_root) == []

    forbidden = pkg_root / "composition" / "mut_compose.py"
    forbidden.write_text("import perf_modeler\n", encoding="utf-8")
    assert any("mut_compose.py" in v for v in scan_directory_tree_gate2(tmp_path, pkg_root))
    forbidden.unlink()

    # Mutation (a): `"flash_attn"` string literal inside search/
    mut_a = pkg_root / "search" / "mut_a.py"
    mut_a.write_text('KERNEL_TAG = "use_flash_attn_backend"\n', encoding="utf-8")
    viol_a = scan_directory_tree_gate2(tmp_path, pkg_root)
    assert any("mut_a.py" in v for v in viol_a), f"Missed mutation (a): {viol_a}"
    mut_a.unlink()

    # Mutation (b): `def lower_conv3d()` identifier inside strategy/
    mut_b = pkg_root / "strategy" / "mut_b.py"
    mut_b.write_text("def lower_conv3d(x: int) -> int:\n    return x\n", encoding="utf-8")
    viol_b = scan_directory_tree_gate2(tmp_path, pkg_root)
    assert any("mut_b.py" in v and "conv3d" in v for v in viol_b), f"Missed mutation (b): {viol_b}"
    mut_b.unlink()

    # Mutation (c): stealth statement-count dispatchers (`len(spec.body)`, `len(workload.body)`, `len(body)`,
    # `len(stmts)`, `len(statements)`, `len(workload.statements)`, `*.num_statements`, `*.statement_count`, aliases)
    mut_c = pkg_root / "strategy" / "mut_c.py"
    stmt_dispatch_snippets = (
        "def choose(spec: object) -> str:\n    if len(spec.body) == 4:\n        return 'x'\n    return 'y'\n",
        "def choose(workload: object) -> str:\n    if len(workload.body) == 3:\n        return 'x'\n    return 'y'\n",
        "def choose(body: list) -> str:\n    if len(body) == 4:\n        return 'x'\n    return 'y'\n",
        "def choose(stmts: tuple) -> str:\n    if len(stmts) in (2, 4):\n        return 'x'\n    return 'y'\n",
        "def choose(statements: list) -> str:\n    if len(statements) == 4:\n        return 'x'\n    return 'y'\n",
        "def choose(workload: object) -> str:\n    if len(workload.statements) == 4:\n        return 'x'\n    return 'y'\n",
        "def choose(spec: object) -> str:\n    if spec.num_statements == 4:\n        return 'x'\n    return 'y'\n",
        "def choose(spec: object) -> str:\n    if spec.statement_count == 5:\n        return 'x'\n    return 'y'\n",
        "def choose(spec: object) -> str:\n    n = len(spec.body)\n    if n == 4:\n        return 'x'\n    return 'y'\n",
        "def choose(spec: object) -> str:\n    match len(spec.body):\n        case 4:\n            return 'x'\n    return 'y'\n",
    )
    for snippet in stmt_dispatch_snippets:
        mut_c.write_text(snippet, encoding="utf-8")
        viol_c = scan_directory_tree_gate2(tmp_path, pkg_root)
        assert any("mut_c.py" in v and "statement-count" in v for v in viol_c), (
            f"Missed statement-count mutation:\n{snippet}\ngot: {viol_c}"
        )
    mut_c.unlink()

    # Mutation (d): `from c550_machine_opt import ...` forbidden legacy import
    mut_d = pkg_root / "analysis" / "mut_d.py"
    mut_d.write_text("from c550_machine_opt import legacy_model\n", encoding="utf-8")
    viol_d = scan_directory_tree_gate2(tmp_path, pkg_root)
    assert any("mut_d.py" in v and "c550_machine_opt" in v for v in viol_d), f"Missed mutation (d): {viol_d}"
    mut_d.unlink()

    # Mutation (e): G2.2 interface purity violations in `strategy/transforms.py`
    transforms_py = pkg_root / "strategy" / "transforms.py"
    for forbidden_sym, bad_src in (
        ("WorkloadSpec", "from gpu_perf_sim.spec.ir import WorkloadSpec\n"),
        ("HardwareProfile", "from gpu_perf_sim.op_sim.profile import HardwareProfile\n"),
        ("ProgramPlan", "def lower(p: 'ProgramPlan') -> None:\n    return None\n"),
        ("KernelPlan", "def check(obj: object) -> object:\n    return obj.KernelPlan\n"),
    ):
        transforms_py.write_text(bad_src, encoding="utf-8")
        viol_e = scan_directory_tree_gate2(tmp_path, pkg_root)
        assert any("transforms.py" in v and "G2.2" in v and forbidden_sym in v for v in viol_e), (
            f"Missed G2.2 mutation for {forbidden_sym}: {viol_e}"
        )
    transforms_py.unlink()

    assert scan_directory_tree_gate2(tmp_path, pkg_root) == []
