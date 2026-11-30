"""Packed self-attention extend: count the visible score pairs and provide a
semantic reference for the packed query rows returned to the caller."""

from itertools import accumulate


def extend_work(
    seq_lens,
    extend_lens,
    prefix_lens,
    heads,
    key_width,
    value_width,
    *,
    causal=True,
    sliding_window_size=None,
):
    """Return exact mathematical work when valid prefix and extension lengths are supplied."""
    if seq_lens is None or (extend_lens is None and prefix_lens is None):
        return None
    lengths = list(seq_lens)
    if extend_lens is None:
        extend_lens = [n - p for n, p in zip(lengths, prefix_lens, strict=True)]
    if prefix_lens is None:
        prefix_lens = [n - e for n, e in zip(lengths, extend_lens, strict=True)]
    pairs = []
    for n, e, p in zip(lengths, extend_lens, prefix_lens, strict=True):
        if p < 0 or e < 0 or p + e != n:
            raise ValueError("The prefix plus the number of new query tokens must equal the KV length")
        if sliding_window_size is not None and sliding_window_size >= 0:
            # The backend includes the key at distance exactly sliding_window_size.
            unrestricted = min(e, max(0, sliding_window_size - p))
            pairs.append(
                unrestricted * p
                + unrestricted * (unrestricted + 1) // 2
                + (e - unrestricted) * (sliding_window_size + 1)
            )
        elif causal:
            pairs.append(e * p + e * (e + 1) // 2)
        else:
            pairs.append(e * n)
    scores = sum(pairs) * heads
    return {
        "kv_lengths": lengths,
        "prefix_lengths": list(prefix_lens),
        "extend_lengths": list(extend_lens),
        "query_token_offsets": [0, *accumulate(extend_lens)],
        "per_request_score_pairs_per_head": pairs,
        "useful_score_pairs": scores,
        "qk_flops": 2 * scores * key_width,
        "pv_flops": 2 * scores * value_width,
        "native_sdpa_input_score_shape_elements": sum(n * n for n in lengths) * heads,
    }


def extend_reference(
    query,
    output,
    k_cache,
    v_cache,
    req_to_token,
    req_pool_indices,
    seq_lens,
    extend_prefix_lens,
    extend_seq_lens,
    *,
    scaling=None,
    enable_gqa=False,
    causal=True,
    sliding_window_size=None,
):
    """Evaluate only the packed query rows returned to the caller."""
    import torch
    from torch.nn.functional import scaled_dot_product_attention

    begin = 0
    for row, length, prefix, new in zip(
        req_pool_indices.tolist(),
        seq_lens.tolist(),
        extend_prefix_lens.tolist(),
        extend_seq_lens.tolist(),
        strict=True,
    ):
        end = begin + new
        if new:
            slots = req_to_token[row, :length].long()
            q = query[begin:end].transpose(0, 1).unsqueeze(0)
            k = k_cache.index_select(0, slots).to(q.dtype).transpose(0, 1).unsqueeze(0)
            v = v_cache.index_select(0, slots).to(q.dtype).transpose(0, 1).unsqueeze(0)
            mask = None
            window = sliding_window_size is not None and sliding_window_size >= 0
            if causal or window:
                q_position = torch.arange(prefix, prefix + new, device=q.device)[:, None]
                k_position = torch.arange(length, device=q.device)[None, :]
                mask = k_position <= q_position
                if window:
                    mask &= k_position >= q_position - sliding_window_size
            block = scaled_dot_product_attention(
                q, k, v, attn_mask=mask, scale=scaling, enable_gqa=enable_gqa
            )
            output[begin:end].copy_(block.squeeze(0).transpose(0, 1))
        begin = end
    return output


def request_source(ordinal, begin, new, prefix, total, options):
    """Specialize a positive-length packed row using the three observed host vectors."""
    win = options.get("sliding_window_size")
    has_window = win is not None and win >= 0
    causal = bool(options["causal"])
    mask = "None"
    use_intrinsic_causal = causal and prefix == 0 and not has_window
    body = [
        "def extend_one(query, output, k_cache, v_cache, req_to_token, req_pool_indices, seq_lens, extend_prefix_lens, extend_seq_lens):",
        f"    q = query[{begin}:{begin+new}].transpose(0, 1).unsqueeze(0)",
        f"    req = req_pool_indices[{ordinal}:{ordinal+1}]",
        f"    slots = torch.index_select(req_to_token[:, :{total}], 0, req).reshape(-1)",
        "    k = torch.index_select(k_cache, 0, slots).transpose(0, 1).unsqueeze(0)",
        "    v = torch.index_select(v_cache, 0, slots).transpose(0, 1).unsqueeze(0)",
    ]
    if has_window or (causal and prefix > 0):
        body.extend(
            [
                f"    qpos = torch.arange({prefix}, {prefix+new}, device=query.device).view({new}, 1)",
                f"    kpos = torch.arange({total}, device=query.device).view(1, {total})",
                "    mask = kpos <= qpos",
            ]
        )
        if has_window:
            body.append(f"    mask = mask & (kpos >= qpos - {win})")
        mask = "mask"
    body.extend(
        [
            f"    ctx = F.scaled_dot_product_attention(q, k, v, attn_mask={mask}, scale={options['scaling']!r}, "
            f"is_causal={use_intrinsic_causal!r}, enable_gqa={options['enable_gqa']!r})",
            f"    return output[{begin}:{begin+new}].copy_(ctx.squeeze(0).transpose(0, 1))",
        ]
    )
    return "\n".join(body)
