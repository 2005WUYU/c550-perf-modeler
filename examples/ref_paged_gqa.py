import torch
import torch.nn.functional as F


def paged_gqa(q, k_pool, v_pool, page_table, kv_lens):
    """Attend to the valid prefix in each sequence's physical KV pages."""
    b, pages = page_table.shape
    _, page_tokens, kv_heads, key_width = k_pool.shape
    capacity = pages * page_tokens
    page_ids = page_table.reshape(-1)
    k = torch.index_select(k_pool, 0, page_ids).reshape(b, capacity, kv_heads, key_width).transpose(1, 2)
    v = torch.index_select(v_pool, 0, page_ids).reshape(b, capacity, kv_heads, v_pool.shape[-1]).transpose(1, 2)
    pos = torch.arange(capacity, device=q.device)
    keep = pos.view(1, 1, 1, capacity) < kv_lens.view(b, 1, 1, 1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=keep, enable_gqa=True)


def kv_cache_update(k_cache, v_cache, slots, k, v):
    """Overwrite the physical token slots in both caches and return their aliases."""
    k_cache.index_copy_(0, slots, k)
    v_cache.index_copy_(0, slots, v)
    return k_cache, v_cache


def kv_cache_write(k_cache, v_cache, slots, k, v):
    """Update both key and value caches in token, head, dimension order."""
    k_cache[slots] = k
    v_cache[slots] = v
    return k_cache, v_cache


def decode_request_rows(query, output, k_cache, v_cache, req_to_token, req_pool_indices, seq_lens):
    """Single-token decode, NHD cache and a physical token-address table indexed by request."""
    batch, query_heads, width = query.shape
    capacity = req_to_token.shape[1]
    heads, value_width = v_cache.shape[1:]
    rows = torch.index_select(req_to_token, 0, req_pool_indices)
    pos = torch.arange(capacity, device=query.device)
    live = pos.view(1, capacity) < seq_lens.view(batch, 1)
    slots = torch.where(live, rows, 0).reshape(-1)
    keys = torch.index_select(k_cache, 0, slots).reshape(batch, capacity, heads, width).transpose(1, 2)
    values = torch.index_select(v_cache, 0, slots).reshape(batch, capacity, heads, value_width).transpose(1, 2)
    ctx = F.scaled_dot_product_attention(query.unsqueeze(2), keys, values, attn_mask=live.view(batch, 1, 1, capacity),
                                         scale=width ** -0.5, enable_gqa=True)
    return output.copy_(ctx.squeeze(2))
