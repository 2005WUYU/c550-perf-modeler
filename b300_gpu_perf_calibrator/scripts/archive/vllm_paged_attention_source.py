"""Describe the vLLM-MetaX FlashAttention read on a packed batch of causal queries."""

from math import ceil

from vllm_fused_contracts import tensor_spec


def paged_attention_source(entry, kv_lengths, query_offsets):
    query, _, _, out, _, *options = entry["args"]
    if any(t is not None and t.get("shape") != [0] for t in options):
        raise ValueError("an additional scale tensor changes the attention contract")
    state = entry["context_inputs"]
    cache, table = state["kv_cache"], state["block_table"]
    # The MACA FlashAttention backend takes these exact two views of its LBNHC pool.
    _, heads, page_size, packed_width = cache["shape"]
    d = state["head_size"]
    if heads != state["num_kv_heads"] or packed_width != 2 * d or state["head_size_v"] != d:
        raise ValueError("a different cache layout needs its own view of the physical buffer")
    if state.get("sliding_window") is not None or state.get("causal") is not True:
        raise ValueError("the captured mask needs window or non-causal semantics")
    if len(query_offsets) != len(kv_lengths) + 1 or query_offsets[0] != 0:
        raise ValueError("packed query offsets do not describe this batch")
    source = ["def paged(query, pool, block_table, out):", "    pages = pool.transpose(1, 2)"]
    outputs = []
    for row, (begin, end, length) in enumerate(zip(query_offsets, query_offsets[1:], kv_lengths)):
        new = end - begin
        if not new:
            continue
        if length < new or length > page_size * table["shape"][1]:
            raise ValueError("invalid causal attention length for this table")
        prefix = length - new
        suffix = str(row)
        source.extend(
            [
                f"    ids{suffix} = block_table[{row}, :{ceil(length / page_size)}].long()",
                f"    packed{suffix} = torch.index_select(pages, 0, ids{suffix}).reshape(-1, {heads}, {packed_width})[:{length}]",
                f"    k{suffix}, v{suffix} = packed{suffix}.split({d}, dim=-1)",
                f"    k{suffix} = k{suffix}.transpose(0,1).unsqueeze(0)",
                f"    v{suffix} = v{suffix}.transpose(0,1).unsqueeze(0)",
                f"    q{suffix} = query[{begin}:{end}].transpose(0,1).unsqueeze(0)",
            ]
        )
        mask, causal = "None", not prefix
        if prefix and new > 1:
            source.extend(
                [
                    f"    qi{suffix} = torch.arange({prefix}, {length}, device=query.device)",
                    f"    ki{suffix} = torch.arange({length}, device=query.device)",
                    f"    mask{suffix} = ki{suffix}.unsqueeze(0) <= qi{suffix}.unsqueeze(1)",
                ]
            )
            mask = f"mask{suffix}"
        source.append(
            f"    ctx{suffix} = F.scaled_dot_product_attention(q{suffix}, k{suffix}, v{suffix}, "
            f"attn_mask={mask}, is_causal={causal!r}, enable_gqa=True)"
        )
        source.append(f"    out[{begin}:{end}].copy_(ctx{suffix}.squeeze(0).transpose(0,1))")
        outputs.append((begin, end))
    if not outputs or query_offsets[-1] > query["shape"][0]:
        raise ValueError("the captured query does not contain the declared active rows")
    source.append("    return out")
    return {
        "code": "\n".join(source),
        "inputs": {
            k: tensor_spec(v)
            for k, v in (("query", query), ("pool", cache), ("block_table", table), ("out", out))
        },
        "outputs": tensor_spec(out),
        "precision": entry.get("precision", {}),
    }
