"""Translate captured ATen calls to ordinary, auditable PyTorch programs."""

from vllm_fused_contracts import tensor_spec


def lower_contract(entry):
    op = entry["schema"].split("(", 1)[0]
    args, kwargs, out = entry["args"], entry["kwargs"], entry["outputs"]
    inputs = {}

    def expression(value):
        if isinstance(value, dict) and "shape" in value:
            name = f"x{len(inputs)}"
            inputs[name] = tensor_spec(value)
            return name
        if isinstance(value, list):
            return "[" + ", ".join(expression(v) for v in value) + "]"
        if isinstance(value, str) and value.startswith("torch."):
            return value
        return repr(value)

    def descriptor(value):
        return [descriptor(t) for t in value] if isinstance(value, list) else tensor_spec(value)

    outputs = out if isinstance(out, list) else [out]
    if not outputs or not all(isinstance(t, dict) and "device" in t for t in outputs):
        raise NotImplementedError("host scalar or no tensor return")
    devices = {t["device"].split(":")[0] for t in outputs if isinstance(t, dict)}
    devices.update(a["device"].split(":")[0] for a in args if isinstance(a, dict) and "device" in a)
    if devices == {"cpu"}:
        raise NotImplementedError("host computation")
    if "cpu" in devices:
        from scripts.vllm_host_transfer import transfer_spec
        host_kind = entry.get("host_memory")
        if host_kind is None:
            cpu = next((v for v in [*args,*outputs] if isinstance(v,dict) and v.get("device")=="cpu"),{})
            if isinstance(cpu.get("is_pinned"),bool):
                host_kind = "pinned" if cpu["is_pinned"] else "pageable"
        if host_kind:
            spec = transfer_spec(entry,host_kind)
            if spec is not None:
                return {"kernel_spec":spec.to_dict()}
        raise NotImplementedError("host/device transfer requires the source and destination memory domains")
    if not op.startswith("aten::"):
        raise NotImplementedError("no four-field reference for " + op)
    name = op.split("::")[1]
    if name in {"slice.Tensor", "select.int"}:
        x = expression(args[0])
        axis = args[1] if len(args) > 1 else 0
        index = [":"] * len(args[0]["shape"])
        if name == "slice.Tensor":
            start, end, step = (list(args[2:]) + [None, None, None])[:3]
            index[axis] = ":".join("" if v is None else str(v) for v in (start, end, step))
        else:
            index[axis] = repr(args[2])
        call = x + "[" + ", ".join(index) + "]"
    elif name in {
        "view",
        "reshape",
        "expand",
        "split.Tensor",
        "transpose.int",
        "flatten.using_ints",
        "argmax",
        "clone",
    }:
        x = expression(args[0])
        method = name.split(".")[0]
        operands = [expression(v) for v in args[1:]]
        operands.extend(f"{k}={expression(v)}" for k, v in kwargs.items())
        call = f"{x}.{method}({', '.join(operands)})"
    elif name in {"alias", "detach", "detach_", "resolve_conj", "resolve_neg"}:
        if "complex" in args[0]["dtype"] and name.startswith("resolve"):
            raise NotImplementedError("complex view flags were not captured")
        call = expression(args[0])
    elif name == "index.Tensor":
        x, indices = args
        if (
            len(indices) == 1
            and indices[0]["dtype"] in {"torch.int32", "torch.int64"}
            and len(indices[0]["shape"]) == 1
        ):
            # Advanced indexing admits negative indices. Shift them into the domain
            # before index_select, whose PyTorch contract only accepts nonnegative IDs.
            a, ids = expression(x), expression(indices[0])
            call = f"torch.index_select({a}, 0, torch.where({ids} < 0, {ids} + {a}.shape[0], {ids}))"
        else:
            raise NotImplementedError("advanced indexing with several or masked axes")
    elif name in {"empty.memory_format", "empty_like", "arange", "zeros", "new_ones"}:
        y = outputs[0]
        dtype = y["dtype"]
        if name == "arange":
            call = f"torch.arange({', '.join(expression(v) for v in args)}, dtype={dtype}, device='cuda')"
        elif name == "empty_like":
            call = f"torch.empty_like({expression(args[0])}, dtype={dtype}, device='cuda')"
        elif name == "new_ones":
            call = f"{expression(args[0])}.new_ones({args[1]!r}, dtype={dtype})"
        else:
            call = f"torch.{name.split('.')[0]}({args[0]!r}, dtype={dtype}, device='cuda')"
    elif name in {
        "copy_",
        "fill_.Scalar",
        "fill_.Tensor",
        "zero_",
        "to.dtype",
        "to.device",
        "to.dtype_layout",
        "cumsum.out",
    }:
        x = expression(args[0])
        if name == "cumsum.out":
            dest = expression(kwargs["out"])
            call = f"{dest}.copy_(torch.cumsum({x}, {args[1]}, dtype={outputs[0]['dtype']}))"
        elif name.startswith("to."):
            converted = f"{x}.to({outputs[0]['dtype']})"
            copy = outputs[0]["alias"] != args[0]["alias"] and outputs[0]["dtype"] == args[0]["dtype"]
            call = converted + ".clone()" if copy else converted
        else:
            call = f"{x}.{name.split('.')[0]}({', '.join(expression(v) for v in args[1:])})"
    elif name in {"sub.Tensor", "eq.Tensor", "eq.Scalar", "ne.Tensor"}:
        left, right = (expression(a) for a in args[:2])
        if name == "sub.Tensor" and kwargs.get("alpha", 1) != 1:
            right = f"{right} * {kwargs['alpha']!r}"
        operator = {"sub": "-", "eq": "==", "ne": "!="}[name.split(".")[0]]
        call = f"{left} {operator} {right}"
    else:
        raise NotImplementedError("no captured semantics for " + op)
    return {
        "code": f"def operator({', '.join(inputs)}):\n    return {call}",
        "inputs": inputs,
        "outputs": descriptor(out),
        "precision": entry.get("precision", {}),
    }
