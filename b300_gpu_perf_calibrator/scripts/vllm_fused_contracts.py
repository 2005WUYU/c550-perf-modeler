"""PyTorch semantics for explicit destination-writing vLLM operators.

The normalization and SiLU programs follow vLLM's reference IR. The public
dispatcher returns None for these operations. The source returns each mutated
destination, so the KernelSpec includes its layout and write traffic.
"""

from perf_modeler.extractor.pytorch_extractor import parse_dtype


_NAMES = {"_C::rms_norm", "_C::fused_add_rms_norm", "_C::silu_and_mul", "_moe_C::moe_sum"}


def tensor_spec(tensor):
    return {
        "shape": tensor["shape"],
        "dtype": parse_dtype(tensor["dtype"]).value,
        "strides": tensor["stride"],
        "offset_elements": tensor["offset"],
    }


def storage_overlap(a, b):
    """Two views of a workspace can belong to disjoint byte intervals."""
    if a.get("alias") != b.get("alias") or 0 in a["shape"] or 0 in b["shape"]:
        return False

    def bounds(t):
        displacements = [(size - 1) * stride for size, stride in zip(t["shape"], t["stride"])]
        width = parse_dtype(t["dtype"]).bytes_exact
        first = t["offset"] + sum(min(0, d) for d in displacements)
        last = t["offset"] + sum(max(0, d) for d in displacements)
        return first * width, (last + 1) * width

    lo, hi = bounds(a)
    start, stop = bounds(b)
    return lo < stop and start < hi


def lower_fused(entry):
    op = entry["schema"].split("(", 1)[0]
    if op == "vllm::moe_forward":
        from vllm_moe_source import moe_source

        if "scoring_func" not in entry.get("context_inputs", {}):
            raise ValueError("Missing forward-context router, activation or expert weights")
        return moe_source(entry)
    if op == "vllm::unified_attention_with_output":
        raise ValueError("Paged in-place attention needs sequence lengths and query offsets for this call")
    if op in {"_moe_C::moe_align_block_size", "vllm::mctlassEx_fused_moe_bf16_gemm"}:
        return routed_request(entry)
    if op == "_C_cache_ops::reshape_and_cache_flash":
        from vllm_kv_contract import cache_child_request

        return cache_child_request(entry)
    if op == "vllm::unified_kv_cache_update":
        from vllm_kv_contract import request

        return request(entry)
    if op == "aten::linear":
        x, w, *bias = entry["args"]
        operands = {"x": x, "weight": w}
        b = entry["kwargs"].get("bias", bias[0] if bias else None)
        if b is not None:
            operands["bias"] = b
        names = ", ".join(operands)
        return {
            "code": f"def operator({names}):\n    return F.linear({names})",
            "inputs": {k: tensor_spec(t) for k, t in operands.items()},
            "outputs": tensor_spec(entry["outputs"]),
            "precision": entry.get("precision", {}),
        }
    if op == "_moe_C::topk_softmax":
        return router_contract(entry)
    if op in {"aten::mm.out", "aten::bmm.out", "aten::matmul.out"}:
        a, b = entry["args"]
        dest = entry["kwargs"]["out"]
        if storage_overlap(dest, a) or storage_overlap(dest, b):
            raise ValueError("overlapping input/output matrix storage requires an alias-preserving source")
        method = op.split("::")[1].split(".")[0]
        return {
            "code": f"def operator(a, b, out):\n    return torch.{method}(a, b, out=out)",
            "inputs": {k: tensor_spec(v) for k, v in (("a", a), ("b", b), ("out", dest))},
            "outputs": tensor_spec(dest),
            "precision": entry.get("precision", {}),
        }
    if op == "vllm::all_gather":
        x, dim, size, group = entry["args"]
        ranks = entry.get("tp_ranks")
        if not ranks or not group.startswith("tp:") or len(ranks) != size:
            raise ValueError("the source collective needs the observed group membership")
        ndim = len(x["shape"])
        dim %= ndim
        order = list(range(1, ndim + 1))
        order.insert(dim, 0)
        shape = entry["outputs"]["shape"]
        code = (
            "import torch.distributed as dist\ndef operator(x):\n"
            f"    group = dist.new_group(ranks={ranks!r})\n"
            f"    buffer = x.new_empty(({size}, *x.shape))\n"
            "    dist.all_gather_into_tensor(buffer, x, group=group)\n"
            f"    return buffer.permute({order!r}).contiguous().reshape({shape!r})"
        )
        return {
            "code": code,
            "inputs": {"x": tensor_spec(x)},
            "outputs": tensor_spec(entry["outputs"]),
            "precision": entry.get("precision", {}),
        }
    if op == "vllm::all_reduce":
        x, group_name = entry["args"]
        ranks = entry.get("tp_ranks")
        if not ranks or not group_name.startswith("tp:"):
            raise ValueError("model-parallel group membership was not captured")
        return {
            "code": (
                "import torch.distributed as dist\ndef operator(x):\n"
                f"    group = dist.new_group(ranks={ranks!r})\n"
                "    return dist.nn.functional.all_reduce(x, group=group)"
            ),
            "inputs": {"x": tensor_spec(x)},
            "outputs": tensor_spec(entry["outputs"]),
            "precision": entry.get("precision", {}),
        }
    if op not in _NAMES:
        return None
    # Keyword names come from the registered operator schema in the active build.
    # These operators have no nested defaults or tensor lists in their schema.
    parameters = entry["schema"].split("(", 1)[1].rsplit(") ->", 1)[0]
    names = [
        field.strip().split()[-1].split("=")[0] for field in parameters.split(",") if field.strip() != "*"
    ]
    bound = {**dict(zip(names, entry["args"])), **entry["kwargs"]}
    values = [bound.get(n) for n in names]
    dest_index = 1 if op == "_moe_C::moe_sum" else 0
    if not entry["writes"] or names[dest_index] not in entry["writes"]:
        raise ValueError("destination mutation is missing from the captured schema")
    if op == "_C::fused_add_rms_norm" and not set(names[:2]).issubset(entry["writes"]):
        raise ValueError("both fused residual destinations must be writable")

    if op == "_C::silu_and_mul":
        out, x = values
        if x["shape"][-1] % 2:
            raise ValueError("SiLU-and-mul needs equal gate and value widths")
        inputs = {"x": x, "out": out}
        body = ["gate, up = x.chunk(2, dim=-1)", "return out.copy_(F.silu(gate) * up)"]
        outputs = [out]
    elif op == "_moe_C::moe_sum":
        x, out, *options = values
        if any(v is not None for v in options) or len(x["shape"]) != 3:
            raise ValueError("expert-map reduction needs its routing inputs")
        inputs = {"x": x, "out": out}
        body = ["return out.copy_(x.float().sum(dim=1).to(out.dtype))"]
        outputs = [out]
    else:
        if len(values) > 4 and (names[4:] != ["zero_centered"] or values[4] not in (None, False)):
            raise ValueError("the normalization uses a different weight transform")
        fused = op == "_C::fused_add_rms_norm"
        if fused:
            x, residual, weight, eps = values[:4]
            inputs = {"x": x, "residual": residual}
            body = ["f = x.float() + residual.float()", "saved = f.to(x.dtype)"]
        else:
            out, x, weight, eps = values[:4]
            inputs = {"x": x, "out": out}
            body = ["f = x.float()"]
        if not isinstance(eps, (int, float)):
            raise ValueError("the RMS epsilon must be supplied by the operator contract")
        body.append(f"normalized = f * torch.rsqrt((f*f).mean(-1, keepdim=True) + {eps!r})")
        if weight is not None:
            inputs["weight"] = weight
            body.append("normalized = normalized.to(weight.dtype) * weight")
        if fused:
            body.extend(["x.copy_(normalized.to(x.dtype))", "residual.copy_(saved)", "return x, residual"])
            outputs = [x, residual]
        else:
            body.append("return out.copy_(normalized.to(x.dtype))")
            outputs = [out]

    buffers = list(inputs.values())
    if any(storage_overlap(left, right) for i, left in enumerate(buffers) for right in buffers[i + 1 :]):
        raise ValueError("aliased fused operands need an explicit shared-storage source contract")
    code = f"def operator({', '.join(inputs)}):\n    " + "\n    ".join(body)
    return {
        "code": code,
        "inputs": {k: tensor_spec(v) for k, v in inputs.items()},
        "outputs": [tensor_spec(v) for v in outputs],
        "precision": entry.get("precision", {}),
    }


def router_contract(entry):
    weights, ids, indices, logits, renormalize, bias, padding = entry["args"]
    if bias is not None:
        raise ValueError("biased expert selection requires the router's score correction semantics")
    operands = dict(logits=logits, weights=weights, ids=ids, indices=indices)
    if padding is not None:
        operands["padding"] = padding
    body = [
        "rows, experts = logits.shape",
        "k = weights.shape[1]",
        "p = F.softmax(logits.float(), dim=-1)",
        "v, i = torch.topk(p, k, dim=-1)",
    ]
    if renormalize:
        body.append("v = v / v.sum(dim=-1, keepdim=True)")
    if padding is not None:
        body.extend(
            ["v = v.masked_fill(padding.unsqueeze(1), 0.0)", "i = i.masked_fill(padding.unsqueeze(1), -1)"]
        )
    # C550's token_expert_indices uses slot-major numbering even for padded rows.
    body.extend(
        [
            "row = torch.arange(rows, device=logits.device, dtype=indices.dtype)",
            "slot = torch.arange(k, device=logits.device, dtype=indices.dtype)",
            "indices.copy_(row.unsqueeze(1) + slot.unsqueeze(0) * rows)",
            "weights.copy_(v)",
            "ids.copy_(i.to(ids.dtype))",
            "return weights, ids, indices",
        ]
    )
    return {
        "code": f"def router({', '.join(operands)}):\n    " + "\n    ".join(body),
        "inputs": {name: {**tensor_spec(t), "alias": t.get("alias")} for name, t in operands.items()},
        "outputs": [tensor_spec(t) for t in (weights, ids, indices)],
        "precision": entry.get("precision", {}),
    }


def routed_request(entry):
    """Preserve actual destination buffers, strides, scalars and the non-quantized dispatcher ABI."""
    op = entry["schema"].split("(", 1)[0]
    align = op == "_moe_C::moe_align_block_size"
    names = (
        ("ids", "experts", "row_block", "slots", "blocks", "padded", "expert_map")
        if align
        else (
            "m",
            "n",
            "k",
            "experts",
            "capacity",
            "topk",
            "x",
            "w",
            "out",
            "a_scale",
            "b_scale",
            "bias",
            "weights",
            "slots",
            "blocks",
            "padded",
            "weighted",
            "filter_expert",
        )
    )
    operands = dict(zip(names, entry["args"], strict=True))
    inputs = {
        key: {**tensor_spec(v), "alias": v.get("alias")}
        for key, v in operands.items()
        if isinstance(v, dict)
    }
    destinations = ("slots", "blocks", "padded") if align else ("out",)
    args = ", ".join(key if key in inputs else repr(v) for key, v in operands.items())
    code = (
        f"def operator({', '.join(inputs)}):\n    torch.ops.{op.replace('::', '.')}({args})"
        f"\n    return {', '.join(destinations)}"
    )
    return {
        "code": code,
        "inputs": inputs,
        "outputs": [inputs[key] for key in destinations],
        "precision": entry.get("precision", {}),
    }
