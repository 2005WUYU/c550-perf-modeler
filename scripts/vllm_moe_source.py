"""Source-level program for a tensor-parallel softmax routed SwiGLU expert block.

The return value is the local projection. vLLM's runner applies TP AllReduce
after moe_forward; that call is represented independently in the worker trace.
"""

from vllm_fused_contracts import tensor_spec


def moe_source(entry):
    state = entry["context_inputs"]
    x, router_argument, shared, input_ids, _, truncation = entry["args"]
    if shared is not None or input_ids is not None or truncation not in (0, x["shape"][-1]):
        raise ValueError("shared or alternate routing input requires a different MoE program")
    if (
        state["scoring_func"] != "softmax"
        or state["activation"] != "silu"
        or state["ep_size"] != 1
        or state["is_sequence_parallel"]
    ):
        raise ValueError("capture uses a different expert activation, router or distribution")
    first, second = state["w13_weight"], state["w2_weight"]
    gate = state.get("router_weight")
    inputs = {"x": tensor_spec(x)}
    if gate is not None:
        inputs["gate"] = tensor_spec(gate)
        logits = "F.linear(x, gate).float()"
    else:
        inputs["logits"] = tensor_spec(router_argument)
        logits = "logits.float()"
    inputs.update(w13=tensor_spec(first), w2=tensor_spec(second))
    k = state["experts_per_token"]
    if first["shape"] != [second["shape"][0], 2 * second["shape"][-1], x["shape"][-1]]:
        raise ValueError("expert weights are not in gate/up then down projection order")
    if state.get("routed_scaling_factor", 1) != 1:
        raise ValueError("router scaling relative to output rounding needs an explicit reference")
    body = [
        f"def moe({', '.join(inputs)}):",
        "    t, h = x.shape",
        f"    p = F.softmax({logits}, dim=-1)",
        f"    weights, ids = torch.topk(p, {k}, dim=-1)",
    ]
    if state["renormalize"]:
        body.append("    weights = weights / weights.sum(dim=-1, keepdim=True)")
    body.extend(
        [
            "    flat = ids.reshape(-1)",
            "    up_weights = torch.index_select(w13, 0, flat)",
            "    down_weights = torch.index_select(w2, 0, flat)",
            f"    states = x.unsqueeze(1).expand(t, {k}, h).reshape(-1, h, 1)",
            "    gate_up = torch.bmm(up_weights, states).squeeze(-1)",
            "    gate_values, up_values = gate_up.chunk(2, dim=-1)",
            "    activated = (F.silu(gate_values.float()) * up_values.float()).to(x.dtype)",
            f"    projected = torch.bmm(down_weights, activated.unsqueeze(-1)).reshape(t, {k}, h)",
            "    weighted = (projected.float() * weights.unsqueeze(-1)).to(x.dtype)",
            "    return weighted.float().sum(dim=1).to(x.dtype)",
        ]
    )
    return {
        "code": "\n".join(body),
        "inputs": inputs,
        "outputs": tensor_spec(entry["outputs"]),
        "precision": entry.get("precision", {}),
    }
