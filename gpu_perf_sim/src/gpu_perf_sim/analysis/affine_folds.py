"""Opt-in normalization of pure, rectangular folds before hardware analysis.

ISL proves coordinate correspondence, not register ownership or performance.
The existing lowering and legality passes must still establish both storage
feasibility and the validity of each proposed implementation.
"""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from gpu_perf_sim.spec import (
    Axis, AxisRef, Binary, ConstInt, ConstVal, Domain, Expr, Fold, LetBinding,
    LinearIndex, Load, StoreOutput, Unary, Update, Var, WorkloadSpec, ax,
    free_axes_ordered, rename_expr, walk_ast,
)

if TYPE_CHECKING:
    import islpy as isl


def _plain(expr: Expr) -> bool:
    # Do not cross lazy branches, state transitions, nested reductions or indirection.
    return all(isinstance(n, (Unary, Binary, Load, ConstVal, Var, AxisRef, LinearIndex, ConstInt))
               for n in walk_ast(expr))


def _final(fold: Fold) -> bool:
    return (fold.emit == "final" and not fold.predicates and fold.init is None
            and _plain(fold.expr))


def _extract(spec: WorkloadSpec) -> list[LetBinding | StoreOutput]:
    """Lift invariant reductions without changing order, operator or result type."""
    used = {s.name for s in spec.body if isinstance(s, LetBinding)}
    used.update(t.name for t in spec.tensors)
    used.update(a.name for a in spec.axes)
    body = []
    for stmt in spec.body:
        axes = stmt.domain.axes
        lifted = {}

        def visit(expr: Expr) -> Expr:
            if isinstance(expr, Unary):
                return replace(expr, x=visit(expr.x))
            if isinstance(expr, Binary):
                return replace(expr, lhs=visit(expr.lhs), rhs=visit(expr.rhs))
            if not isinstance(expr, Fold) or not _final(expr):
                return expr
            free = set(free_axes_ordered(expr))
            if not free < set(axes):
                return expr
            kept = tuple(a for a in axes if a in free)
            # Do not equate distinct floating literals via Python equality
            # (for example +0.0 and -0.0). Only reuse the very same AST node.
            key = id(expr)
            if key not in lifted:
                name = f"_invariant_{len(body)}"
                while name in used:
                    name += "_"
                used.add(name)
                body.append(LetBinding(name, Domain(kept), expr))
                lifted[key] = Var(name, tuple(map(ax, kept)))
            return lifted[key]

        # Only enter eagerly evaluated scalar expressions. An entire statement
        # whose root is a fold is already outside the consumer's scalar tree.
        if isinstance(stmt.expr, (Unary, Binary)):
            stmt = replace(stmt, expr=visit(stmt.expr))
        body.append(stmt)
    return body


def _access(isl, dims, extents, read: Load | StoreOutput, shape) -> isl.Map | None:
    """Total relation from a traversal to *logical* coordinates in one view."""
    # User labels never enter ISL's parser. The only tokens are generated
    # dimension identifiers, decimal integers and fixed punctuation.
    names = {d: f"d{i}" for i, d in enumerate(dims)}
    coords = []
    for ix in read.indices:
        if isinstance(ix, AxisRef):
            coords.append(names[ix.name])
        elif isinstance(ix, ConstInt):
            coords.append(str(int(ix.value)))
        elif isinstance(ix, LinearIndex):
            terms = [str(int(ix.offset)), *(f"{int(c)}*{names[a]}" for a, c in ix.terms if c)]
            coords.append(" + ".join(terms))
        else:
            return None
    box = " and ".join(f"0 <= {names[d]} < {int(extents[d])}" for d in dims)
    relation = isl.Map("{ [" + ",".join(names.values()) + "] -> [" +
                       ",".join(coords) + "] : " + (box or "true") + " }")
    if not relation.range().is_subset(_view_domain(isl, shape)):
        return None
    return relation


def _view_domain(isl, shape):
    bounds = " and ".join(f"0 <= t{i} < {int(n)}" for i, n in enumerate(shape))
    outputs = ",".join(f"t{i}" for i in range(len(shape)))
    return isl.Set("{ [" + outputs + "] : " + (bounds or "true") + " }")


def proves_full_store(spec: WorkloadSpec, tensor: str) -> bool:
    """Check that one unmasked affine writer defines each element exactly once."""
    try:
        import islpy as isl
    except ModuleNotFoundError as exc:
        if exc.name == "islpy":
            raise ModuleNotFoundError("Intermediate coverage checks require islpy (the 'stream' extra)") from exc
        raise

    if spec.global_predicates or spec.segmented_axes or any(not isinstance(a, Axis) for a in spec.axes):
        return False
    if any(isinstance(s, Update) and s.target == tensor for s in spec.body):
        return False
    writers = [s for s in spec.body if isinstance(s, StoreOutput) and s.tensor == tensor]
    if len(writers) != 1 or writers[0].domain.predicates:
        return False
    shape = next(t.shape for t in spec.tensors if t.name == tensor)
    extents = {a.name: a.extent for a in spec.axes}
    relation = _access(isl, writers[0].domain.axes, extents, writers[0], shape)
    return (relation is not None and relation.is_injective()
            and relation.range().is_equal(_view_domain(isl, shape)))


def _aligned(isl, binding, consumer, extents, tensors) -> Fold:
    fold = binding.expr
    outer = binding.domain.axes
    bound, = fold.axes
    domain = consumer.domain.axes
    extra = set(domain) - set(outer)
    if not set(outer) <= set(domain) or len(extra) != 1 or bound in domain:
        return fold
    column, = extra
    if column in free_axes_ordered(fold) or extents[bound] != extents[column]:
        return fold
    if not _plain(consumer.expr):
        return fold
    nodes = tuple(walk_ast(consumer.expr))
    if any(v.indices != tuple(map(ax, outer)) for v in nodes
           if isinstance(v, Var) and v.name == binding.name):
        return fold

    # Align axes by outer scope, then prove that the join of the read maps
    # relates exactly each point to itself. Equal bounds alone do not suffice.
    def varying(expr, axis):
        return {n for n in walk_ast(expr) if isinstance(n, Load) and axis in free_axes_ordered(n)}

    before = varying(fold.expr, bound)
    after = varying(consumer.expr, column)
    if not before or {n.tensor for n in before} != {n.tensor for n in after}:
        return fold
    for a in before:
        shape = tensors[a.tensor].shape
        p = _access(isl, outer + (bound,), extents, a, shape)
        if p is None:
            return fold
        for b in after:
            if b.tensor != a.tensor:
                continue
            c = _access(isl, outer + (column,), extents, b, shape)
            if c is None or not p.domain().is_equal(c.domain()):
                return fold
            if not p.apply_range(c.reverse()).is_equal(p.domain().identity()):
                return fold
    return rename_expr(fold, {bound: column})


def normalize_affine_folds(spec: WorkloadSpec) -> WorkloadSpec:
    """Prepare a new mathematical spec, with no changes to the input or hardware policy.

    This experimental pass requires the 'affine' extra. Unsupported domains
    stay untouched. Extraction and alignment are independent transformations.
    """
    import islpy as isl

    spec.validate()
    if (spec.global_predicates or spec.segmented_axes or spec.mesh.world_size != 1
            or any(not isinstance(axis, Axis) for axis in spec.axes)
            or any(not isinstance(s, (LetBinding, StoreOutput)) or s.domain.predicates
                   for s in spec.body)
            or any(t.role not in {"input", "output"} or t.strides_bits is not None
                   or t.storage_encoding is not None for t in spec.tensors)
            or len({t.base for t in spec.tensors}) != len(spec.tensors)):
        return spec
    extents = {a.name: a.extent for a in spec.axes}
    tensors = {t.name: t for t in spec.tensors}
    body = _extract(spec)
    users = {}
    for i, stmt in enumerate(body):
        for n in walk_ast(stmt.expr):
            if isinstance(n, Var):
                users.setdefault(n.name, set()).add(i)
    for i, stmt in enumerate(body):
        if not isinstance(stmt, LetBinding) or not isinstance(stmt.expr, Fold):
            continue
        uses = users.get(stmt.name, set())
        if len(uses) != 1 or len(stmt.expr.axes) != 1 or not _final(stmt.expr):
            continue
        j, = uses
        aligned = _aligned(isl, stmt, body[j], extents, tensors)
        body[i] = replace(stmt, expr=aligned)
    result = replace(spec, body=tuple(body))
    result.validate()
    return result
