"""Translate a functional torch.export graph into indexed mathematical calls.

Each exported value has a stable ordinal ID (v0, v1, ...), including lifted
parameters and buffers in placeholder order. This preserves call boundaries
for an unfused scenario. It makes no assertion about actual device launches.
No graph execution, tensor reads or target-specific scheduling happen here.
"""

from __future__ import annotations

from dataclasses import replace

from ..spec import (
    Axis, Binary, ConstInt, ConstVal, DType, Domain, Load, NumericalContract,
    Reduce, StoreOutput, TensorView, Unary, WorkloadSpec, ax,
)


def _sum_axes(rank, dims):
    dims = dims or list(range(rank))
    if not rank or any(type(d) is not int or not -rank <= d < rank for d in dims):
        raise ValueError("Expected static, in-range sum dimensions")
    normalized = tuple(d % rank for d in dims)
    if len(set(normalized)) != len(dims):
        raise ValueError("Repeated reduction dimension")
    return normalized


def import_exported(program) -> tuple[WorkloadSpec, ...]:
    """Import one dense, single-output FP32 computation in exported graph order.

    Standard FP32 arithmetic permits reassociation within a reduction. A
    different reduction tree can give different floating-point roundoff.
    Missing semantics raise ValueError without returning a partial sequence.
    """
    import torch
    from torch.export.graph_signature import InputKind, OutputKind

    if not isinstance(program, torch.export.ExportedProgram):
        raise TypeError("Expected a torch.export.ExportedProgram")
    signature = program.graph_signature
    if (len(signature.output_specs) != 1 or
            signature.output_specs[0].kind != OutputKind.USER_OUTPUT):
        raise ValueError("Require a single user output and no mutations")
    if any(s.kind not in (InputKind.USER_INPUT, InputKind.PARAMETER, InputKind.BUFFER,
                          InputKind.CONSTANT_TENSOR) for s in signature.input_specs):
        raise ValueError("Unsupported export input kind")
    if program.range_constraints:
        raise ValueError("Dynamic shapes require a concrete export")

    aten = torch.ops.aten
    unary = {
        aten.abs.default: "abs", aten.neg.default: "neg", aten.tanh.default: "tanh",
        aten.exp.default: "exp", aten.log.default: "log", aten.sqrt.default: "sqrt",
        aten.rsqrt.default: "rsqrt", aten.reciprocal.default: "rcp",
        aten.sin.default: "sin", aten.cos.default: "cos",
    }
    binary = {
        aten.add.Tensor: "add", aten.sub.Tensor: "sub", aten.mul.Tensor: "mul",
        aten.div.Tensor: "div", aten.maximum.default: "max", aten.minimum.default: "min",
    }
    sums = (aten.sum.dim_IntList, aten.sum.default)
    supported = set(unary) | set(binary) | set(sums) | {aten.relu.default}

    values = {}
    seen_storage = set()
    device = None
    calls = []
    last = None
    for node in program.graph.nodes:
        if node.op == "output":
            if not calls or node.args != ((last,),):
                raise ValueError("Expected one final tensor result")
            return tuple(calls)
        if node.op == "call_function":
            if node.target not in supported:
                raise ValueError(f"Unsupported export primitive {node.target}")
            if not node.users:
                raise ValueError("Unused call has no represented consumer")
        elif node.op != "placeholder":
            raise ValueError(f"Unsupported graph operation {node.op}")

        val = node.meta.get("val")
        if not isinstance(val, torch.Tensor) or val.dtype != torch.float32:
            raise ValueError(f"Expected an FP32 tensor at {node.name}")
        if (val.layout != torch.strided or any(type(n) is not int or n <= 0 for n in val.shape)
                or not val.is_contiguous() or val.storage_offset() or val.is_conj() or val.is_neg()):
            raise ValueError(f"Expected static contiguous unaliased storage at {node.name}")
        if device is not None and val.device != device:
            raise ValueError("Only a single device is supported")
        device = val.device
        storage = val.untyped_storage()
        if storage in seen_storage:
            raise ValueError(f"Storage alias at {node.name}")
        seen_storage.add(storage)
        view = TensorView(f"v{len(values)}", tuple(val.shape), DType.FP32, "input")
        values[node] = view
        if node.op == "placeholder":
            continue

        normalized = node.normalized_arguments(program.graph_module, normalize_to_only_use_kwargs=True)
        if normalized is None or normalized.args:
            raise ValueError(f"Cannot normalize arguments for {node.target}")
        args = normalized.kwargs
        source = args.get("input", args.get("self"))
        if not isinstance(source, torch.fx.Node) or source not in values:
            raise ValueError(f"Expected a tensor input for {node.target}")
        inputs = [values[source]]
        shape = inputs[0].shape
        axes = tuple(Axis(f"d{i}", size) for i, size in enumerate(shape))
        coords = tuple(ax(axis.name) for axis in axes)
        value = Load(inputs[0].name, coords)
        reduced = ()
        keep = False
        if node.target in unary:
            value = Unary(unary[node.target], value)
        elif node.target == aten.relu.default:
            value = Binary("max", value, ConstVal(0.0, DType.FP32))
        elif node.target in binary:
            other = args.get("other")
            if (not isinstance(other, torch.fx.Node) or other not in values
                    or values[other].shape != shape):
                raise ValueError("Binary inputs must be equal-shaped tensors")
            if args.get("alpha", 1) != 1:
                raise ValueError("Non-unit alpha requires an explicit multiplication")
            if other is not source:
                inputs.append(values[other])
            value = Binary(binary[node.target], value, Load(values[other].name, coords))
        else:
            reduced = _sum_axes(len(shape), args.get("dim"))
            keep = args.get("keepdim", False)
            value = Reduce(tuple(axes[i].name for i in reduced), "sum", value)

        domain = Domain(tuple(a.name for i, a in enumerate(axes) if i not in reduced))
        indices = tuple(ConstInt(0) if i in reduced else idx
                        for i, idx in enumerate(coords) if keep or i not in reduced)
        expected = tuple(1 if i in reduced else n for i, n in enumerate(shape)
                         if keep or i not in reduced)
        if view.shape != expected:
            raise ValueError(f"Output shape mismatch at {node.name}")
        spec = WorkloadSpec(
            name=f"call{len(calls)}", axes=axes,
            tensors=(*inputs, replace(view, role="output")),
            body=(StoreOutput(view.name, indices, value, domain),),
            numerics=NumericalContract.standard(DType.FP32, DType.FP32, allow_split_reduction=False),
        )
        spec.validate()
        calls.append(spec)
        last = node
    raise ValueError("Missing graph output")
