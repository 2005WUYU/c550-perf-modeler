"""Compare the forecast attention tile mapping to MetaX's paged FA backend."""

import argparse
import gzip, json, math
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median
import torch
import triton
import triton.language as tl
from importlib.util import find_spec
if find_spec("vllm") is None:
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
else:
    from vllm_metax.v1.attention.backends.fa_utils import flash_attn_varlen_func, flash_attn_with_kvcache
from c550_source_candidates import trace_pair
from perf_modeler.c550_harness.operator_trace import extract_invocations
from operator_pmu_control import sample_pmu


@triton.jit
def online(
    q,
    pool,
    pages,
    out,
    LQ: tl.constexpr,
    LK: tl.constexpr,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    PG: tl.constexpr,
    TM: tl.constexpr,
    TK: tl.constexpr,
    TV: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SC: tl.constexpr,
    PACKED: tl.constexpr = False,
    PROB_TERMS: tl.constexpr = 1,
):
    h = tl.program_id(2)
    mi = tl.arange(0, BM)
    ni = tl.arange(0, BK)
    vi = tl.arange(0, BV)
    m = tl.program_id(0) * TM + mi
    vd = tl.program_id(1) * TV + vi
    depth = tl.arange(0, D)
    query = tl.load(q + (m[:, None] * H + h) * D + depth[None, :], (m[:, None] < LQ) & (mi[:, None] < TM), 0.0)
    maxs = tl.full((BM,), -float("inf"), tl.float32)
    denom = tl.full((BM,), 0.0, tl.float32)
    acc = tl.full((BM, BV), 0.0, tl.float32)
    for start in range(0, LK, TK):
        n = start + ni
        valid = (n < LK) & (ni < TK)
        if PACKED:
            token = n
        else:
            page = tl.load(pages + n // PG, valid, other=0)
            token = page * PG + n % PG
        off = token * HK * (2 * D) + (h // (H // HK)) * 2 * D
        keys = tl.load(pool + off[:, None] + depth[None, :], valid[:, None], other=0.0)
        score = tl.dot(query, tl.trans(keys)) * SC
        mask = valid[None, :] & (n[None, :] <= m[:, None] + LK - LQ)
        score = tl.where(mask, score, -float("inf"))
        mx = tl.maximum(maxs, tl.max(score, 1))
        prob = tl.exp(score - mx[:, None])
        values = tl.load(
            pool + off[:, None] + D + vd[None, :],
            valid[:, None] & (vi[None, :] < TV) & (vd[None, :] < D),
            0.0,
        )
        rescale = tl.exp(maxs - mx)
        hi = prob.to(tl.bfloat16)
        update = tl.dot(hi, values)
        if PROB_TERMS == 3:
            residual = prob - hi.to(tl.float32)
            mid = residual.to(tl.bfloat16)
            lo = (residual - mid.to(tl.float32)).to(tl.bfloat16)
            update += tl.dot(mid, values) + tl.dot(lo, values)
        acc = acc * rescale[:, None] + update
        denom = denom * rescale + tl.sum(prob, 1)
        maxs = mx
    tl.store(
        out + (m[:, None] * H + h) * D + vd[None, :],
        acc / denom[:, None],
        (m[:, None] < LQ) & (mi[:, None] < TM) & (vd[None, :] < D) & (vi[None, :] < TV),
    )


@triton.jit
def _single_query_panel(qv, pool, pages, kv_head, positions, depth, columns, width, start,
                        old_max, denominator, acc, LK: tl.constexpr, HK: tl.constexpr,
                        D: tl.constexpr, PG: tl.constexpr, TK: tl.constexpr, TV: tl.constexpr,
                        SC: tl.constexpr, ROUND_PROB: tl.constexpr, PACKED: tl.constexpr):
    n = start + positions
    valid = (positions < TK) & (n < LK)
    if PACKED:
        token = n
    else:
        page = tl.load(pages + n // PG, valid, other=0)
        token = page * PG + n % PG
    off = (token * HK + kv_head) * (2 * D)
    keys = tl.load(pool + off[:, None] + depth[None, :], valid[:, None], other=0.0).to(tl.float32)
    score = tl.sum(keys * qv[None, :], axis=1) * SC
    score = tl.where(valid, score, -float("inf"))
    new_max = tl.maximum(old_max, tl.max(score, axis=0))
    prob = tl.exp(score - new_max)
    values = tl.load(
        pool + off[:, None] + D + columns[None, :],
        valid[:, None] & (columns[None, :] < D) & (width[None, :] < TV),
        0.0,
    ).to(tl.float32)
    rescale = tl.exp(old_max - new_max)
    denominator = denominator * rescale + tl.sum(prob, axis=0)
    if ROUND_PROB:
        # Match the BF16 input to the second MMA in the original lowering.
        prob = prob.to(tl.bfloat16).to(tl.float32)
    acc = acc * rescale + tl.sum(prob[:, None] * values, axis=0)
    return new_max, denominator, acc


@triton.jit
def single_query_vectors(
    q,
    pool,
    pages,
    out,
    LK: tl.constexpr,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    PG: tl.constexpr,
    TK: tl.constexpr,
    TV: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SC: tl.constexpr,
    ROUND_PROB: tl.constexpr,
    PACKED: tl.constexpr = False,
    LOOP_MODE: tl.constexpr = 0,
):
    """One query per head. Compute QK and PV as FP32 vector reductions."""
    h = tl.program_id(2)
    kv_head = h // (H // HK)
    depth = tl.arange(0, D)
    positions = tl.arange(0, BK)
    width = tl.arange(0, BV)
    columns = tl.program_id(1) * TV + width
    qv = tl.load(q + h * D + depth).to(tl.float32)
    old_max = -float("inf")
    denominator = 0.0
    acc = tl.full((BV,), 0.0, tl.float32)
    if LOOP_MODE == 2:
        tl.static_assert(TK < LK and LK <= 2 * TK)
        mx0, den0, acc0 = _single_query_panel(qv, pool, pages, kv_head, positions, depth, columns, width,
            0, old_max, denominator, acc, LK, HK, D, PG, TK, TV, SC, ROUND_PROB, PACKED)
        mx1, den1, acc1 = _single_query_panel(qv, pool, pages, kv_head, positions, depth, columns, width,
            TK, old_max, denominator, acc, LK, HK, D, PG, TK, TV, SC, ROUND_PROB, PACKED)
        mx = tl.maximum(mx0, mx1)
        alpha, beta = tl.exp(mx0-mx), tl.exp(mx1-mx)
        acc = alpha*acc0 + beta*acc1
        denominator = alpha*den0 + beta*den1
    elif LOOP_MODE == 1:
        for start in tl.static_range(0, LK, TK):
            old_max, denominator, acc = _single_query_panel(
                qv, pool, pages, kv_head, positions, depth, columns, width, start, old_max, denominator, acc,
                LK, HK, D, PG, TK, TV, SC, ROUND_PROB, PACKED)
    else:
        for start in range(0, LK, TK):
            old_max, denominator, acc = _single_query_panel(
                qv, pool, pages, kv_head, positions, depth, columns, width, start, old_max, denominator, acc,
                LK, HK, D, PG, TK, TV, SC, ROUND_PROB, PACKED)
    tl.store(out + h * D + columns, acc / denominator, (columns < D) & (width < TV))


def exercise(r, compare_lowerings=False, panel_controls=False, fragment_kernel=None, carry_controls=False,
             phase_controls=False, balanced_ranking=False, clock_controls=False, clock_mask_only=False,
             pv_kernel=None, mma_owners=False, simt_collectives=False, wide_cta=False, layout_geometry=False,
             token_owner_kernel=None, store_control=False, packed_output=False):
    compare_lowerings = compare_lowerings or panel_controls
    c, lens, offsets, strat = r["contract"], r["seq_lens"], r["offsets"], r["strategy"]
    dev = "cuda"
    bf = torch.bfloat16
    shape = c["inputs"]["query"]["shape"]
    tokens, h, d = shape
    cap, hk, pg, packed = c["inputs"]["pool"]["shape"]
    pool = torch.empty((cap, pg, hk, packed), dtype=bf, device=dev)
    chosen = torch.randperm(cap)[: sum(math.ceil(n / pg) for n in lens)]
    tab = torch.zeros(c["inputs"]["block_table"]["shape"], dtype=torch.int32, device=dev)
    refs = []
    fp32_refs = []
    input_digest = sha256()
    block = 0
    q = torch.randn(shape, dtype=bf, device=dev)
    out = torch.empty_like(q)
    tmp = torch.empty_like(q)
    spec = []
    for b, length in enumerate(lens):
        count = math.ceil(length / pg)
        ids = chosen[block : block + count].to(dev)
        block += count
        chunk = torch.randn((count, pg, hk, packed), device=dev, dtype=bf)
        pool.index_copy_(0, ids, chunk)
        tab[b, :count] = ids.int()
        a, z = offsets[b : b + 2]
        m = z - a
        k, v = chunk.flatten(0, 1)[:length].chunk(2, -1)
        qcpu = q[a:z].cpu().float().transpose(0, 1)
        kcpu = k.cpu().float().repeat_interleave(h // hk, 1).transpose(0, 1)
        vcpu = v.cpu().float().repeat_interleave(h // hk, 1).transpose(0, 1)
        mask = torch.arange(length)[None, :] > (torch.arange(m)[:, None] + length - m)
        score = (qcpu @ kcpu.transpose(-1, -2)) * (d**-0.5)
        fp32_ref = (score.masked_fill(mask, float("-inf")).softmax(-1) @ vcpu).transpose(0, 1)
        refs.append(fp32_ref.bfloat16())
        if compare_lowerings:
            fp32_refs.append(fp32_ref)
            for t in (ids, q[a:z], chunk):
                input_digest.update(t.cpu().contiguous().view(torch.uint8).numpy().tobytes())
        tiles = dict(strat["tile_sizes"])
        tm, tk, tv = tiles["AQ0_" + str(m)], tiles["AK2_" + str(length)], tiles["AV1_" + str(d)]
        spec.append((a, z, length, tm, tk, tv))
    expected = torch.cat(refs).cuda()
    k, v = pool.split(d, -1)
    starts = [torch.tensor([0, z - a], device=dev, dtype=torch.int32) for a, z, *_ in spec]
    ends = [torch.tensor([0, n], device=dev, dtype=torch.int32) for n in lens]
    sizes = [torch.tensor([n], device=dev, dtype=torch.int32) for n in lens]

    def native():
        for b, (a, z, n, *_) in enumerate(spec):
            if z - a == 1:
                y = flash_attn_with_kvcache(
                    q=q[a:z].unsqueeze(1),
                    k_cache=k,
                    v_cache=v,
                    block_table=tab[b : b + 1],
                    cache_seqlens=sizes[b],
                    softmax_scale=d**-0.5,
                    causal=True,
                    num_splits=0,
                )
                out[a:z].copy_(y.reshape(z - a, h, d))
            else:
                y = flash_attn_varlen_func(
                    q=q[a:z],
                    k=k,
                    v=v,
                    cu_seqlens_q=starts[b],
                    cu_seqlens_k=ends[b],
                    max_seqlen_q=z - a,
                    max_seqlen_k=n,
                    softmax_scale=d**-0.5,
                    causal=True,
                    block_table=tab[b : b + 1],
                )
                out[a:z].copy_(y)

    def run_tiles(single_atom=False, *, vector=False, direct=False, full_value=False, round_prob=False,
                  packed=None, page_ids=None, panel_tokens=None, policy=None, probability_terms=1, loop_mode=0):
        schedule = policy or strat
        for b, (a, z, n, tm, tk, tv) in enumerate(spec):
            if policy:
                tile = dict(policy["tile_sizes"])
                tm, tk, tv = tile[f"AQ0_{z-a}"], tile[f"AK2_{n}"], tile[f"AV1_{d}"]
            if single_atom:
                # Diagnostic lowering using one native MMA row and contraction tile.
                # Keep the captured value stripe, causal mask and paging semantics.
                tm = min(tm, r["atom_mnk"][0])
                tk = min(tk, r["atom_mnk"][2])
            dst = out[a:z] if direct else tmp[a:z]
            source_pool = pool if packed is None else packed[b]
            lookup = tab[b] if page_ids is None else page_ids[b]
            linear_addresses = packed is not None and page_ids is None
            if panel_tokens is not None:
                tk = panel_tokens
            if vector:
                if z - a != 1 or tm != 1:
                    raise ValueError("Vector control needs a single captured query and a one-row query tile")
                tv = d if full_value else tv
                compiled = single_query_vectors[(1, triton.cdiv(d, tv), h)](
                    q[a:z],
                    source_pool,
                    lookup,
                    dst,
                    n,
                    h,
                    hk,
                    d,
                    pg,
                    tk,
                    tv,
                    triton.next_power_of_2(tk),
                    triton.next_power_of_2(tv),
                    d**-0.5,
                    round_prob,
                    PACKED=linear_addresses,
                    LOOP_MODE=loop_mode,
                    num_warps=schedule["block_threads"] // torch.cuda.get_device_properties(0).warp_size,
                    num_stages=schedule["pipeline_stages"],
                )
            else:
                compiled = online[(triton.cdiv(z - a, tm), triton.cdiv(d, tv), h)](
                    q[a:z],
                    source_pool,
                    lookup,
                    dst,
                    z - a,
                    n,
                    h,
                    hk,
                    d,
                    pg,
                    tm,
                    tk,
                    tv,
                    max(16, triton.next_power_of_2(tm)),
                    max(16, triton.next_power_of_2(tk)),
                    max(16, triton.next_power_of_2(tv)),
                    d**-0.5,
                    PACKED=linear_addresses,
                    PROB_TERMS=probability_terms,
                    num_warps=schedule["block_threads"] // torch.cuda.get_device_properties(0).warp_size,
                    num_stages=schedule["pipeline_stages"],
                )
            if not direct:
                out[a:z].copy_(tmp[a:z])
        return compiled

    def materialize_and_run(vector):
        # Match the source's global edges: convert the table, gather physical
        # pages into a packed allocation, write the attention result, then copy.
        packed = []
        for b, length in enumerate(lens):
            ids = tab[b, : math.ceil(length / pg)].long()
            packed.append(torch.index_select(pool, 0, ids))
        run_tiles(vector=vector, packed=packed)

    methods = {}
    result = {
        "tiles": spec,
        "P_us": r["P_us"],
        "scope": "Implements the selected Q/K/V tiles. Page gather is fused into K/V loads; materialized non-attention edges of the full plan may differ.",
    }
    variants = (
        ("native", native),
        ("tile_candidate", lambda: run_tiles(False)),
        ("register_atom_control", lambda: run_tiles(True)),
    )
    if compare_lowerings:
        result.update(
            input_sha256=input_digest.hexdigest(),
            output_elements=q.numel(),
            query_heads=h,
            kv_heads=hk,
            head_dim=d,
            page_size=pg,
            torch_version=torch.__version__,
            native_entry=flash_attn_with_kvcache.__module__,
            uuid=str(torch.cuda.get_device_properties(0).uuid),
        )
        variants = (
            ("native", native),
            ("mma_tmp_copy", run_tiles),
            ("mma_direct", lambda: run_tiles(direct=True)),
            ("vector_tmp_copy", lambda: run_tiles(vector=True)),
            ("vector_direct", lambda: run_tiles(vector=True, direct=True)),
            ("vector_bf16_prob_direct", lambda: run_tiles(vector=True, direct=True, round_prob=True)),
            ("vector_full_value_direct", lambda: run_tiles(vector=True, direct=True, full_value=True)),
        )
        groups = r.get("launch_groups", [])
        result["launch_groups"] = groups
        if len(groups) == 4 and any("sdpa" in stage for stage in groups[2]):
            variants += (
                ("materialized_mma_tmp_copy", lambda: materialize_and_run(vector=False)),
                ("materialized_vector_tmp_copy", lambda: materialize_and_run(vector=True)),
            )
        expected_fp32 = torch.cat(fp32_refs).cuda()
    if panel_controls:
        (n,) = lens
        count = math.ceil(n / pg)
        dense = [torch.index_select(pool, 0, tab[0, :count].long())]
        identity = [torch.arange(count, device=dev, dtype=torch.int32)]
        def vector(**options):
            return run_tiles(vector=True, direct=True, **options)

        result["selected_dag"] = r["selected_dag"]
        result["control_panels"] = {"vector_page_panel": pg, "vector_two_panels": math.ceil(n / 2),
                                    "vector_one_panel": n}
        variants = (
            ("native", native),
            ("mma_direct", lambda: run_tiles(direct=True)),
            ("mma_page_panel", lambda: run_tiles(direct=True, panel_tokens=pg)),
            ("vector_direct", vector),
            ("vector_page_panel", lambda: vector(panel_tokens=pg)),
            ("vector_two_panels", lambda: vector(panel_tokens=math.ceil(n / 2))),
            ("vector_one_panel", lambda: vector(panel_tokens=n)),
            ("identity_table", lambda: vector(packed=dense, page_ids=identity)),
            ("linear_addresses", lambda: vector(packed=dense)),
        )
        if r.get("probability_terms") == 3:
            variants += (("mma_fp32_probability", lambda: run_tiles(direct=True, probability_terms=3)),)
        historical = r.get("historical_strategy")
        if historical:
            result["historical_strategy"] = historical
            variants += (("historical_mma", lambda: run_tiles(direct=True, policy=historical)),
                         ("historical_vector", lambda: vector(policy=historical)))
        if len(r.get("launch_groups", [])) == 4:
            variants += (("materialized_mma_tmp_copy", lambda: materialize_and_run(vector=False)),)
    if fragment_kernel is not None:
        from c550_paged_fragment import shape_of
        simt = r["routes"]["paged_online_simt"]
        mma = r["routes"]["packed_paged_online"]
        key, width, threads = shape_of(mma)
        vkey, _, _ = shape_of(simt)
        stream = torch.cuda.current_stream()
        def fragments(panel, stream_terms=False):
            fragment_kernel((panel, width, threads, stream_terms), q, pool, tab, out, n, h, hk, d, pg, stream)
        variants = (
            ("native", native),
            ("simt_selected", lambda: run_tiles(vector=True, direct=True, policy=simt)),
            ("simt_half_panel", lambda: run_tiles(vector=True, direct=True, policy=simt,
                                                  panel_tokens=max(16, vkey//2))),
            ("simt_one_panel", lambda: run_tiles(vector=True, direct=True, policy=simt, panel_tokens=n)),
            ("mma_triton", lambda: run_tiles(direct=True, policy=mma, probability_terms=3)),
            ("mma_register", lambda: fragments(key)),
            ("mma_register_half_panel", lambda: fragments(max(16,key//2))),
            ("mma_stream_components", lambda: fragments(key, True)),
        )
    if mma_owners:
        def cached(leader):
            config = (key,width,threads,False,d,math.ceil(n/pg),leader)
            fragment_kernel(config,q,pool,tab,out,n,h,hk,d,pg,stream)
        old = shape_of(r.get("old_mma_policy",mma))
        def original_mma(mode):
            config = (*old,False) if mode == "direct" else (*old,False,d,math.ceil(n/pg),mode == "leader")
            fragment_kernel(config,q,pool,tab,out,n,h,hk,d,pg,stream)
        result["mma_old_tile"] = old
        result["mma_current_tile"] = [key,width,threads]
        def vector_choice(**options):
            return run_tiles(vector=True,direct=True,policy=simt,**options)
        selected = vector_choice if r["selected_dag"] == "paged_online_simt" else lambda: cached(True)
        variants = (("chosen",selected), ("native",native), ("simt",vector_choice),
                    ("simt_full_v",lambda: vector_choice(full_value=True)),
                    ("simt_half_k",lambda: vector_choice(panel_tokens=(n+1)//2)),
                    ("mma_direct",lambda: fragments(key)), ("mma_cached",lambda: cached(False)),
                    ("mma_leader",lambda: cached(True)), ("mma_entire_k",lambda: fragments(n)),
                    ("mma_triton",lambda: run_tiles(direct=True,policy=mma,probability_terms=3)),
                    ("old_direct",lambda: original_mma("direct")), ("old_cached",lambda: original_mma("cached")),
                    ("old_leader",lambda: original_mma("leader")))
    if simt_collectives:
        from c550_paged_collective import normalization_control, segmented
        from c550_paged_fragment import shape_of
        simt = r["routes"]["paged_online_simt"]
        mma = r["routes"]["packed_paged_online"]
        panel,stripe,threads = shape_of(simt)
        def flat(**options):
            return run_tiles(direct=True,vector=True,policy=simt,**options)
        def flat_waves(waves):
            policy = {**simt,"block_threads":waves*torch.cuda.get_device_properties(0).warp_size}
            return run_tiles(direct=True,vector=True,policy=policy)
        def grouped(groups):
            return segmented[(triton.cdiv(d,stripe),h)](q,pool,tab,out,h,hk,d,pg,n,
                triton.next_power_of_2(n),stripe,triton.next_power_of_2(stripe),groups,
                num_warps=threads//torch.cuda.get_device_properties(0).warp_size)
        cpu_scores = score.squeeze(1)
        cpu_max = cpu_scores.amax(dim=-1)
        cpu_denom = (cpu_scores-cpu_max[:,None]).exp().sum(dim=-1)
        constants = torch.stack((cpu_max,cpu_denom),dim=-1).to(dev)
        def norm_control(given):
            return normalization_control[(triton.cdiv(d,stripe),h)](q,pool,tab,constants,out,h,hk,d,pg,n,
                triton.next_power_of_2(n),stripe,triton.next_power_of_2(stripe),given,
                num_warps=threads//torch.cuda.get_device_properties(0).warp_size)
        chosen = flat if r["selected_dag"] == "paged_online_simt" else lambda: run_tiles(direct=True,policy=mma,probability_terms=3)
        variants = (("chosen",chosen),("native",native),("flat",flat),
                    ("flat_static",lambda:norm_control(0)),("given_max",lambda:norm_control(1)),
                    ("given_max_den",lambda:norm_control(2)),
                    ("two_groups",lambda:grouped(2)),("four_groups",lambda:grouped(4)),
                    ("eight_groups",lambda:grouped(8)),
                    *((f"flat_w{waves}",lambda w=waves:flat_waves(w)) for waves in (1,2,4,8)),
                    ("full_value",lambda:flat(full_value=True)),
                    ("two_panels",lambda:flat(panel_tokens=(n+1)//2)),
                    ("mma",lambda:run_tiles(direct=True,policy=mma,probability_terms=3)))
        if token_owner_kernel is not None:
            elements = min(simt["vector_width_bytes"] // 2, stripe, d)
            stream = torch.cuda.current_stream().cuda_stream
            def owned(waves, preload, packed=False):
                config = (d, stripe, elements, waves * 64, panel, pg, n, h, hk, preload, packed)
                token_owner_kernel(config, q, pool, tab, out, stream)

            variants = [("chosen", chosen), ("native", native)]
            if store_control:
                variants.extend((("scalar_store", lambda: owned(threads//64, False)),
                                 ("packed_store", lambda: owned(threads//64, False, True))))
            else:
                for waves in (1, 2, 4, 8):
                    variants.append((f"flat_w{waves}", lambda w=waves: flat_waves(w)))
                    variants.append((f"owned_w{waves}", lambda w=waves: owned(w, False, packed_output)))
                    variants.append((f"preload_w{waves}", lambda w=waves: owned(w, True, packed_output)))
        if wide_cta:
            variants = (("chosen",chosen),("wide_cta",lambda:flat_waves(16)),("flat_static",lambda:norm_control(0)))
        if layout_geometry:
            keys,values=pool.split(d,-1)
            key_ordered=keys.permute(2,0,1,3).contiguous()
            value_ordered=values.permute(2,0,1,3).contiguous()
            key_plain=keys.contiguous()
            value_plain=values.contiguous()
            used=tab[0,:math.ceil(n/pg)].long()
            dense_k=key_ordered.index_select(1,used)
            dense_v=value_ordered.index_select(1,used)
            def layout(kind,key_buf,value_buf,capacity):
                return normalization_control[(triton.cdiv(d,stripe),h)](q,key_buf,tab,constants,out,h,hk,d,pg,n,
                    triton.next_power_of_2(n),stripe,triton.next_power_of_2(stripe),0,separate_v=value_buf,
                    PAGE_CAP=capacity,LAYOUT=kind,num_warps=threads//torch.cuda.get_device_properties(0).warp_size)
            variants=(("chosen",chosen),("original",lambda:norm_control(0)),
                      ("separate",lambda:layout(1,key_plain,value_plain,cap)),
                      ("head_major",lambda:layout(2,key_ordered,value_ordered,cap)),
                      ("head_major_direct",lambda:layout(3,dense_k,dense_v,dense_k.shape[1])))
    if carry_controls:
        split = r["two_panel_tile"]
        result["two_panel_tile"] = split
        variants = (
            ("native", native), ("chosen", vector),
            ("two_loop", lambda: vector(panel_tokens=split)),
            ("two_static", lambda: vector(panel_tokens=split,loop_mode=1)),
            ("two_independent", lambda: vector(panel_tokens=split,loop_mode=2)),
            ("whole", lambda: vector(panel_tokens=n)),
            ("two_identity", lambda: vector(panel_tokens=split,packed=dense,page_ids=identity)),
            ("whole_identity", lambda: vector(panel_tokens=n,packed=dense,page_ids=identity)),
            ("two_linear", lambda: vector(panel_tokens=split,packed=dense)),
            ("whole_linear", lambda: vector(panel_tokens=n,packed=dense)),
            ("mma_alternative", lambda: run_tiles(direct=True,policy=r["routes"]["packed_paged_online"],probability_terms=3)),
        )
    partial = {}
    if phase_controls:
        from c550_paged_phase_control import phase_controls as make_phase_controls
        simt = r["routes"]["paged_online_simt"]
        mma = r["routes"]["packed_paged_online"]
        simt_tiles = dict(simt["tile_sizes"])
        stripe = simt_tiles[f"AV1_{d}"]
        result["phase_grid"] = [1,triton.cdiv(d,stripe),h]
        partial = make_phase_controls(q,pool,tab[0],score,vcpu,n,h,hk,d,pg,stripe,simt)
        def matrix():
            return run_tiles(direct=True,policy=mma,probability_terms=3)
        def vectors(**options):
            return run_tiles(direct=True,vector=True,policy=simt,**options)
        selected_path = vectors if r["selected_dag"] == "paged_online_simt" else matrix
        variants = (("native",native),("chosen",selected_path),("simt_route",vectors),("mma_route",matrix),
                    ("half_panel",lambda: vectors(panel_tokens=(n+1)//2)),
                    ("full_value",lambda: vectors(full_value=True)))
        if not balanced_ranking:
            variants += tuple((label,entry[0]) for label,entry in partial.items())
    if pv_kernel:
        from c550_paged_phase_control import phase_controls as make_parts
        simt = r["routes"]["paged_online_simt"]
        stripe = dict(simt["tile_sizes"])[f"AV1_{d}"]
        # The value and probability inputs to every isolated PV come from this
        # exact query/cache pair, prepared outside the measured GPU activity.
        probabilities = score.softmax(-1).contiguous().cuda()
        compact = dense[0].flatten(0,1)[:n,:,d:].contiguous()
        baseline = make_parts(q,pool,tab[0],score,vcpu,n,h,hk,d,pg,stripe,simt)["indexed_pv"]
        partial = {"pv_triton":baseline}
        pv_paths = (
            ("pv_wide","wide",pool,tab[0]), ("pv_volatile_wide","volatile_wide",pool,tab[0]),
            ("pv_scalar_same","scalar_same",pool,tab[0]),
            ("pv_lane_scalar","lane_scalar",pool,tab[0]), ("pv_parallel_merge","merge_parallel",pool,tab[0]),
            ("pv_identity","wide",dense[0],identity[0]), ("pv_linear","linear",dense[0],identity[0]),
            ("pv_compact","compact",compact,identity[0]),
        )
        stream = torch.cuda.current_stream()
        for label,mode,source,lookup in pv_paths:
            def run_pv(mode=mode,source=source,lookup=lookup):
                pv_kernel(mode,stripe,simt["block_threads"],source,lookup,probabilities,out,n,h,hk,d,pg,stream)
            partial[label] = (run_pv,out,expected)
        def mma_pv_control():
            return run_tiles(direct=True,policy=r["routes"]["packed_paged_online"],probability_terms=3)
        def vector_pv_control(**options):
            return run_tiles(direct=True,vector=True,policy=simt,**options)
        from c550_paged_fragment import shape_of
        key, width, threads = shape_of(r["routes"]["packed_paged_online"])
        def mma_register_control(panel=key):
            fragment_kernel((panel,width,threads,False),q,pool,tab,out,n,h,hk,d,pg,stream)
        def complete_pv(mode):
            pv_kernel(mode,stripe,simt["block_threads"],pool,tab[0],q,out,n,h,hk,d,pg,stream)
        selected_path = vector_pv_control if r["selected_dag"]=="paged_online_simt" else mma_register_control
        variants = (("native",native),("chosen",selected_path),("simt",vector_pv_control),
                    ("mma_register",mma_register_control),("mma",mma_pv_control),
                    ("mma_two_panels",lambda:mma_register_control((n+1)//2)),
                    ("mma_one_panel",lambda:mma_register_control(n)),
                    ("full_value",lambda:vector_pv_control(full_value=True)),
                    ("two_panel",lambda:vector_pv_control(panel_tokens=(n+1)//2)),
                    ("complete_wide",lambda:complete_pv("complete_wide")),
                    ("complete_volatile_wide",lambda:complete_pv("complete_volatile_wide")),
                    ("complete_scalar",lambda:complete_pv("complete_scalar")),
                    *((label,val[0]) for label,val in partial.items()))
    if clock_controls:
        from c550_paged_clock_control import bound_clocks
        simt = r["routes"]["paged_online_simt"]
        tk, tv = spec[0][-2:]
        if tk != n:
            raise ValueError("The clocked lowering owns a whole row in one panel.")
        times_device, clock_work = bound_clocks(q,pool,tab[0],out,n,h,hk,d,pg,tv,simt)
        variants = (("chosen",vector),*clock_work.items())
    observed = {}
    for name, fn in variants:
        try:
            if compare_lowerings:
                out.fill_(float("nan"))
            compiled = fn()
            torch.cuda.synchronize()
        except Exception as ex:
            result[name] = {"error": str(ex)[:2200]}
            continue
        if name in partial:
            _, value, gold = partial[name]
            delta = (value.float() - gold.float()).abs()
            result[name] = {"max_abs":delta.max().item(),
                            "within_default":torch.allclose(value,gold,rtol=0.016,atol=1e-5),
                            "scope":"isolated intermediate with its own explicit output"}
        else:
            delta = (expected.float() - out.float()).abs()
            result[name] = {
                "max_abs": delta.max().item(),
                "bitwise_differences": int((out != expected).sum()),
                "within_default": torch.allclose(out, expected, rtol=0.016, atol=1e-5),
                "rms_abs": delta.square().mean().sqrt().item(),
            }
        if compare_lowerings:
            if panel_controls and compiled is not None:
                props = {key: getattr(compiled, key, None) for key in ("n_regs", "n_spills")}
                metadata = compiled.metadata
                props.update({key: getattr(metadata, key, None)
                              for key in ("shared", "num_warps", "num_ctas", "num_stages")})
                outputs = compiled.asm
                props["compiler_outputs"] = list(outputs)
                llvm_key = next((key for key in ("llir", "llvmir", "llvm", "ll") if key in outputs), None)
                if llvm_key is not None:
                    llvm = outputs[llvm_key]
                    props["llir_sha256"] = sha256(llvm.encode()).hexdigest()
                    props["llvm_call_sites"] = dict(Counter(re.findall(r"\bcall\b[^\n]*?@(llvm\.mxc\.[\w.]+)\(", llvm)))
                for kind, blob in outputs.items():
                    if isinstance(blob, bytes):
                        props["binary_format"] = kind
                        props["binary_sha256"] = sha256(blob).hexdigest()
                result[name]["compiled"] = props
                if clock_controls:
                    artifacts = Path("compiler")
                    artifacts.mkdir(exist_ok=True)
                    for kind, blob in compiled.asm.items():
                        if kind == "llir" or isinstance(blob,bytes) or kind in {"amdgcn","mxgcn","asm"}:
                            destination = artifacts / f"{n}-{name}.{kind}"
                            destination.write_bytes(blob if isinstance(blob,bytes) else blob.encode())
            if name in partial:
                methods[name] = fn
                continue
            actual_bits = out.view(torch.int16)
            abs_err = (out.float() - expected_fp32).abs()
            result[name].update(
                bitwise_differences=int((actual_bits != expected.view(torch.int16)).sum()),
                outside_bf16_default=int((~torch.isclose(out, expected, rtol=0.016, atol=1e-5)).sum()),
                max_abs_vs_unrounded_fp32=abs_err.max().item(),
                rms_vs_unrounded_fp32=abs_err.square().mean().sqrt().item(),
            )
            observed[name] = actual_bits.clone()
        methods[name] = fn
    if clock_controls:
        result["clock_mask_validation"] = {}
        for name in ("clock_linked","clock_one_cta","clock_no_stores"):
            times_device.fill_(-1)
            methods[name]()
            changed = (times_device.cpu() != -1).view(-1,4)
            result["clock_mask_validation"][name] = {
                "updated_words":int(changed.sum()), "updated_ctas":int(changed.any(1).sum()),
                "first_cta_words":int(changed[0].sum()), "total_ctas":len(changed)}
        if clock_mask_only:
            return result
    if methods:
        if compare_lowerings:
            result["method_bit_differences_vs_direct"] = {
                name: int((value != observed[direct]).sum())
                for name, direct in (
                    ("mma_tmp_copy", "mma_direct"),
                    ("vector_tmp_copy", "vector_direct"),
                    ("materialized_mma_tmp_copy", "mma_direct"),
                    ("materialized_vector_tmp_copy", "vector_direct"),
                    ("vector_full_value_direct", "vector_direct"),
                    ("vector_bf16_prob_direct", "vector_direct"),
                )
                if (value := observed.get(name)) is not None and direct in observed
            }
        prime = methods["simt_route"] if balanced_ranking else methods["simt"] if mma_owners else methods["chosen"] if clock_controls or pv_kernel or simt_collectives else None
        tags, events = trace_pair(methods, 11 if prime else 7, before_each=prime)
        inv = extract_invocations(events, [m for ls in tags.values() for m in ls])
        for name, fn in methods.items():
            calls = [inv[m] for m in tags[name]]
            result[name].update(
                us=median(sum(e["duration_us"] for e in q) for q in calls),
                activities=calls,
                pmu=None if balanced_ranking else sample_pmu(
                    torch,
                    fn,
                    lambda: ((prime if pv_kernel or mma_owners or simt_collectives else fn)(), torch.cuda.synchronize()),
                    2,
                    (
                        (
                            "global_load_requests",
                            "global_store_requests",
                            "shared_load_transactions",
                            "dram_read_transactions",
                            "l2_read_transactions",
                        )
                        if compare_lowerings
                        else ("global_store_requests", "dram_read_transactions", "l2_read_transactions")
                    ),
                ),
            )
        if clock_controls:
            for key in ("clock_neutral","clock_linked"):
                if key not in methods:
                    continue
                result[key]["timestamps"] = []
                for _ in range(9):
                    methods["chosen"]()
                    methods[key]()
                    result[key]["timestamps"].append(times_device.cpu().tolist())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare-lowerings", action="store_true", help="run single-query output and FP32 reduction controls"
    )
    parser.add_argument("--plans", type=Path, default=Path("paged.json"))
    parser.add_argument("--panel-controls", action="store_true")
    parser.add_argument("--fragment-controls", action="store_true")
    parser.add_argument("--carry-controls", action="store_true")
    parser.add_argument("--phase-controls", action="store_true")
    parser.add_argument("--balanced-ranking", action="store_true")
    parser.add_argument("--clock-controls", action="store_true")
    parser.add_argument("--clock-mask-only", action="store_true")
    parser.add_argument("--pv-layout", action="store_true")
    parser.add_argument("--mma-owners", action="store_true")
    parser.add_argument("--simt-collectives", action="store_true")
    parser.add_argument("--token-owners", action="store_true",
                        help="compare compiled token ownership and V preloading at fixed Q/K/V tiles")
    parser.add_argument("--store-control", action="store_true", help="pair scalar and vector BF16 output stores")
    parser.add_argument("--packed-output", action="store_true", help="use packed vector BF16 stores in owned/preload variants")
    parser.add_argument("--wide-cta", action="store_true")
    parser.add_argument("--layout-geometry", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(98912)
    result = []
    output = args.output or (
        "paged-lowering-results.json.gz" if args.compare_lowerings else "paged-results.json.gz"
    )
    plans = json.loads(args.plans.read_bytes())
    token_owner_kernel = None
    if args.token_owners or args.store_control:
        from c550_paged_token_owner import build
        token_owner_kernel = build(plans, store_control=args.store_control, packed_output=args.packed_output)
    fragment = None
    if args.fragment_controls or args.pv_layout or args.mma_owners:
        from c550_paged_fragment import build
        fragment = build(plans,compare_online_panels=args.pv_layout or args.mma_owners,compare_owners=args.mma_owners)
    if args.clock_controls:
        from c550_paged_clock_control import build_clock_bitcode
        build_clock_bitcode()
    pv_kernel = None
    if args.pv_layout:
        from c550_paged_pv import build
        pv_kernel = build(plans)
    for r in plans:
        result.append(exercise(r, compare_lowerings=args.compare_lowerings,
                               panel_controls=args.panel_controls or token_owner_kernel is not None or args.fragment_controls or args.carry_controls
                                              or args.phase_controls or args.clock_controls or args.pv_layout,
                               fragment_kernel=fragment, carry_controls=args.carry_controls,
                               phase_controls=args.phase_controls, balanced_ranking=args.balanced_ranking,
                               clock_controls=args.clock_controls, clock_mask_only=args.clock_mask_only,
                               pv_kernel=pv_kernel,mma_owners=args.mma_owners,simt_collectives=args.simt_collectives or token_owner_kernel is not None,
                               wide_cta=args.wide_cta,layout_geometry=args.layout_geometry,token_owner_kernel=token_owner_kernel,
                               store_control=args.store_control,packed_output=args.packed_output))
        with gzip.open(output, "wt") as f:
            json.dump(result, f, separators=(",", ":"))
        if args.compare_lowerings or args.panel_controls:
            print(
                len(result),
                r["seq_lens"],
                {
                    k: v.get("us", v.get("error"))
                    for k, v in result[-1].items()
                    if isinstance(v, dict) and ("us" in v or "error" in v)
                },
                flush=True,
            )
