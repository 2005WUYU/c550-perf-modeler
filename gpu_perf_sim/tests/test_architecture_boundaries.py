"""AST static architecture boundary tests for gpu_perf_sim."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src" / "gpu_perf_sim"
HW_PROBE_DIR = SRC_ROOT / "hw_probe"
OP_SIM_DIR = SRC_ROOT / "op_sim"
VALIDATION_DIR = SRC_ROOT / "validation"

FORBIDDEN_LEGACY_IMPORTS: Tuple[str, ...] = ("c550_machine_opt",)
FORBIDDEN_OP_SIM_FRAMEWORK_IMPORTS: Tuple[str, ...] = (
    "torch",
    "vllm",
    "triton",
    "flash_attn",
)
FORBIDDEN_OP_SIM_TOKENS: Tuple[str, ...] = (
    "C550",
    "C600",
    "H100",
    "MI300",
    "bsm_direct",
)


def _iter_python_files(directory: Path) -> List[Path]:
    assert directory.is_dir(), f"Expected package directory to exist: {directory}"
    files = sorted(directory.rglob("*.py"))
    assert files, f"Expected at least one Python file under {directory}"
    return files


def _matches_package_prefix(module_name: str, forbidden_roots: Sequence[str]) -> str | None:
    parts = [p for p in module_name.split(".") if p]
    for root in forbidden_roots:
        if root in parts or module_name == root or module_name.startswith(f"{root}."):
            return root
    return None


def scan_ast_forbidden_imports(
    source: str,
    file_label: str,
    forbidden_roots: Sequence[str],
) -> List[str]:
    """Detect direct or dynamic (`__import__` / `import_module`) imports of forbidden packages."""
    tree = ast.parse(source, filename=file_label)
    violations: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                hit = _matches_package_prefix(alias.name, forbidden_roots)
                if hit is not None:
                    violations.append(
                        f"{file_label}:{node.lineno} imports forbidden package {hit!r} via `import {alias.name}`"
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            hit = _matches_package_prefix(mod, forbidden_roots)
            if hit is not None:
                violations.append(
                    f"{file_label}:{node.lineno} imports forbidden package {hit!r} via `from {mod} import ...`"
                )
            for alias in node.names:
                combined = f"{mod}.{alias.name}".strip(".")
                hit_alias = _matches_package_prefix(combined, forbidden_roots)
                if hit_alias is not None and hit is None:
                    violations.append(
                        f"{file_label}:{node.lineno} imports forbidden package {hit_alias!r} via `{combined}`"
                    )
        elif isinstance(node, ast.Call):
            func_name = ""
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            if func_name in {"__import__", "import_module"} and node.args:
                first_arg = node.args[0]
                if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
                    hit = _matches_package_prefix(first_arg.value, forbidden_roots)
                    if hit is not None:
                        violations.append(
                            f"{file_label}:{node.lineno} dynamically imports forbidden package {hit!r}"
                        )

    return violations


def _collect_docstring_node_ids(tree: ast.AST) -> set[int]:
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_ids.add(id(node.body[0].value))
    return doc_ids


def scan_ast_forbidden_vendor_branches_and_literals(
    source: str,
    file_label: str,
    forbidden_tokens: Sequence[str],
) -> List[str]:
    """Detect vendor/chip-name branches or string literals inside op_sim AST."""
    tree = ast.parse(source, filename=file_label)
    doc_ids = _collect_docstring_node_ids(tree)
    lowered = [(tok, tok.lower()) for tok in forbidden_tokens]
    violations: List[str] = []

    def _check_text(text: str, lineno: int, context: str) -> None:
        text_low = text.lower()
        for orig_tok, low_tok in lowered:
            if low_tok in text_low:
                violations.append(
                    f"{file_label}:{lineno} contains forbidden vendor/hack token {orig_tok!r} in {context}: {text!r}"
                )

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            ctx = "docstring" if id(node) in doc_ids else "string literal"
            _check_text(node.value, getattr(node, "lineno", 0), ctx)
        elif isinstance(node, (ast.If, ast.IfExp, ast.Compare, ast.match_case)):
            sub_tree = (
                node.test
                if isinstance(node, (ast.If, ast.IfExp))
                else (node.pattern if isinstance(node, ast.match_case) else node)
            )
            for child in ast.walk(sub_tree):
                if isinstance(child, ast.Name):
                    _check_text(child.id, getattr(child, "lineno", getattr(node, "lineno", 0)), "branch identifier")
                elif isinstance(child, ast.Attribute):
                    _check_text(child.attr, getattr(child, "lineno", getattr(node, "lineno", 0)), "branch attribute")

    return violations


def _scan_files_for_imports(files: Iterable[Path], forbidden_roots: Sequence[str]) -> List[str]:
    all_violations: List[str] = []
    for py_path in files:
        rel = py_path.relative_to(PROJECT_ROOT).as_posix()
        all_violations.extend(
            scan_ast_forbidden_imports(py_path.read_text(encoding="utf-8"), rel, forbidden_roots)
        )
    return all_violations


def test_required_package_layout_exists() -> None:
    expected_op_sim_modules = [
        "__init__.py",
        "profile.py",
        "specs.py",
        "plans.py",
        "residency.py",
        "memory.py",
        "compute.py",
        "scheduler.py",
        "fabric.py",
        "bounds.py",
        "predict.py",
    ]
    for mod in expected_op_sim_modules:
        assert (OP_SIM_DIR / mod).is_file(), f"Missing op_sim/{mod}"

    for sub in ("common", "adapters", "extensions", "probes"):
        assert (HW_PROBE_DIR / sub / "__init__.py").is_file(), f"Missing hw_probe/{sub}/__init__.py"

    for sub in ("pilots", "regression", "witnesses", "external"):
        assert (VALIDATION_DIR / sub / "__init__.py").is_file(), f"Missing validation/{sub}/__init__.py"


def test_zero_c550_machine_opt_imports_in_hw_probe_and_op_sim() -> None:
    files = _iter_python_files(HW_PROBE_DIR) + _iter_python_files(OP_SIM_DIR)
    violations = _scan_files_for_imports(files, FORBIDDEN_LEGACY_IMPORTS)
    assert not violations, "Forbidden c550_machine_opt imports detected:\n" + "\n".join(violations)


def test_zero_framework_imports_in_op_sim() -> None:
    files = _iter_python_files(OP_SIM_DIR)
    violations = _scan_files_for_imports(files, FORBIDDEN_OP_SIM_FRAMEWORK_IMPORTS)
    assert not violations, "Forbidden framework imports detected in op_sim:\n" + "\n".join(violations)


def test_zero_vendor_or_chip_branches_in_op_sim() -> None:
    files = _iter_python_files(OP_SIM_DIR)
    violations: List[str] = []
    for py_path in files:
        rel = py_path.relative_to(PROJECT_ROOT).as_posix()
        violations.extend(
            scan_ast_forbidden_vendor_branches_and_literals(
                py_path.read_text(encoding="utf-8"),
                rel,
                FORBIDDEN_OP_SIM_TOKENS,
            )
        )
    assert not violations, "Forbidden vendor/chip-name branches or tokens detected in op_sim:\n" + "\n".join(violations)


def test_ast_scanners_catch_synthetic_violations() -> None:
    assert scan_ast_forbidden_imports("import c550_machine_opt.codegen\n", "synthetic.py", FORBIDDEN_LEGACY_IMPORTS)
    assert scan_ast_forbidden_imports("from torch.nn import functional\n", "synthetic.py", FORBIDDEN_OP_SIM_FRAMEWORK_IMPORTS)
    assert scan_ast_forbidden_imports(
        "import importlib\nimportlib.import_module('triton.language')\n",
        "synthetic.py",
        FORBIDDEN_OP_SIM_FRAMEWORK_IMPORTS,
    )
    for tok in FORBIDDEN_OP_SIM_TOKENS:
        code = f"def f(gpu: str) -> int:\n    if gpu == {tok!r}:\n        return 1\n    return 0\n"
        assert scan_ast_forbidden_vendor_branches_and_literals(code, "synthetic.py", FORBIDDEN_OP_SIM_TOKENS)


def test_framework_adapters_translate_math_without_choosing_plans() -> None:
    violations = []
    for package in ("spec", "analysis", "strategy", "search", "op_sim", "composition", "adapters"):
        forbidden = (("op_sim", "strategy", "search", "composition", "hw_probe", "validation")
                     if package == "adapters" else ("adapters", "torch"))
        for path in _iter_python_files(SRC_ROOT / package):
            violations.extend(scan_ast_forbidden_imports(path.read_text(), str(path), forbidden))
    assert not violations, "\n".join(violations)
