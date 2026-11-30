"""Isolated packed-GQA phase kernels. Their explicit outputs are materialized outside the fused contract."""

import torch
import triton
import triton.language as tl


@triton.jit
def empty_grid():
    return


@triton.jit
def paged_piece(q, pool, table, scores, probabilities, result, LK: tl.constexpr, H: tl.constexpr,
                HK: tl.constexpr, D: tl.constexpr, PG: tl.constexpr, TV: tl.constexpr,
                N: tl.constexpr, V: tl.constexpr, PHASE: tl.constexpr):
    h, stripe = tl.program_id(2), tl.program_id(1)
    tokens = tl.arange(0, N)
    columns = stripe * TV + tl.arange(0, V)
    stripe_id = h * tl.num_programs(1) + stripe
    if PHASE == 0 or PHASE == 1 or PHASE == 3 or PHASE == 5:
        physical = tl.load(table + tokens // PG, tokens < LK, other=0) * PG + tokens % PG
        offset = (physical * HK + h // (H // HK)) * (2 * D)
    if PHASE == 0:
        tl.store(result + stripe_id * LK + tokens, physical, tokens < LK)
    elif PHASE == 1:
        depth = tl.arange(0, D)
        query = tl.load(q + h * D + depth).to(tl.float32)
        keys = tl.load(pool + offset[:, None] + depth[None, :], tokens[:, None] < LK, 0).to(tl.float32)
        score = tl.sum(query[None, :] * keys, 1) * (D ** -0.5)
        tl.store(result + stripe_id * LK + tokens, score, tokens < LK)
    elif PHASE == 2:
        score = tl.load(scores + h * LK + tokens, tokens < LK, other=-float('inf'))
        prob = tl.exp(score - tl.max(score,0))
        prob /= tl.sum(prob,0)
        tl.store(result + stripe_id * LK + tokens, prob, tokens < LK)
    elif PHASE == 3 or PHASE == 5:
        if PHASE == 5:
            score = tl.load(scores + h * LK + tokens, tokens < LK, other=-float('inf'))
            prob = tl.exp(score - tl.max(score,0))
            denominator = tl.sum(prob,0)
        else:
            prob = tl.load(probabilities + h * LK + tokens, tokens < LK, other=0)
        values = tl.load(pool + offset[:, None] + D + columns[None, :],
                         (tokens[:, None] < LK) & (columns[None, :] < D), 0).to(tl.float32)
        context = tl.sum(prob[:, None] * values,0)
        if PHASE == 5:
            context /= denominator
        tl.store(result + h * D + columns, context, columns < D)
    else:
        value = tl.load(q + h * D + columns, columns < D, other=0)
        tl.store(result + h * D + columns, value, columns < D)


def phase_controls(query, pool, table, cpu_scores, cpu_values, n, h, hk, d, pg, tile, policy):
    stripes = triton.cdiv(d, tile)
    scores = cpu_scores.contiguous().cuda()
    weights = cpu_scores.softmax(-1)
    probabilities = weights.contiguous().cuda()
    cache_ids = table.cpu()[torch.arange(n) // pg] * pg + torch.arange(n) % pg
    reference = (weights @ cpu_values).transpose(0, 1).contiguous().bfloat16()
    expected = (
        cache_ids.view(1,1,n).expand(h,stripes,n).int(),
        cpu_scores.expand(h,stripes,n), weights.expand(h,stripes,n), reference, query.cpu(), reference,
    )
    names = ('addresses', 'indexed_qk', 'softmax', 'indexed_pv', 'output_copy', 'scores_to_context')
    rows = {}
    for phase, name in enumerate(names):
        gold = expected[phase].contiguous().cuda()
        output = torch.empty_like(gold)
        def launch(mode=phase, dst=output):
            return paged_piece[(1,stripes,h)](
                query,pool,table,scores,probabilities,dst,n,h,hk,d,pg,tile,
                triton.next_power_of_2(n),triton.next_power_of_2(tile),mode,
                num_warps=policy["block_threads"]//torch.cuda.get_device_properties(0).warp_size,
                num_stages=policy["pipeline_stages"])
        rows[name] = (launch,output,gold)
    untouched = torch.zeros(1,device=query.device)
    def launch_empty():
        return empty_grid[(1,stripes,h)](
            num_warps=policy["block_threads"]//torch.cuda.get_device_properties(0).warp_size,
            num_stages=policy["pipeline_stages"])
    rows["empty"] = (launch_empty,untouched,untouched)
    return rows
