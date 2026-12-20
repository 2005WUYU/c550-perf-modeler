"""Phase 3 Wave 3C-2 — Compact Triton 3.6.0 & mcBLAS Witness Schedules for W06 & W08."""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import torch
import triton
import triton.language as tl


# ============================================================================
# W06: Gated DeltaNet (GDN) Chunkwise WY Prefill (on-chip state vs HBM state)
# ============================================================================
@triton.jit
def w06_gdn_wy_chunk_kernel(
    qkv_ptr,          # [B, H, S, 384] bf16
    gb_ptr,           # [B, H, S, 2] fp32 (g <= 0, beta in (0, 1))
    wy_w_ptr,         # [B * H, num_chunks, C, 128] bf16
    wy_u_ptr,         # [B * H, num_chunks, C, 128] bf16
    gamma_ptr,        # [B * H, num_chunks, C] fp32
    S,
    NUM_CHUNKS: tl.constexpr,
    CHUNK_C: tl.constexpr,
    LOG2_C: tl.constexpr,
):
    pid = tl.program_id(0)
    bh = pid // NUM_CHUNKS
    chunk_id = pid % NUM_CHUNKS

    offs_c = tl.arange(0, CHUNK_C)
    seq_offs = chunk_id * CHUNK_C + offs_c
    mask_s = seq_offs < S

    # QKV layout per token: [Q: 0..128, K: 128..256, V: 256..384]
    base_qkv = (bh * S + seq_offs[:, None]) * 384
    offs_d = tl.arange(0, 128)[None, :]

    k_c = tl.load(qkv_ptr + base_qkv + 128 + offs_d, mask=mask_s[:, None], other=0.0).to(tl.bfloat16)
    v_c = tl.load(qkv_ptr + base_qkv + 256 + offs_d, mask=mask_s[:, None], other=0.0).to(tl.bfloat16)

    base_gb = (bh * S + seq_offs) * 2
    g_c = tl.load(gb_ptr + base_gb + 0, mask=mask_s, other=0.0).to(tl.float32)
    beta_c = tl.load(gb_ptr + base_gb + 1, mask=mask_s, other=0.0).to(tl.float32)

    gamma_c = tl.cumsum(g_c, axis=0)
    tl.store(gamma_ptr + pid * CHUNK_C + offs_c, gamma_c)

    # Gram matrix K @ K^T: [C, C]
    kk = tl.dot(k_c, tl.trans(k_c))
    strict_tril = offs_c[:, None] > offs_c[None, :]
    diff_g = tl.where(strict_tril, gamma_c[:, None] - gamma_c[None, :], 0.0)
    a_mat = tl.where(strict_tril, beta_c[:, None] * tl.exp(diff_g) * kk, 0.0)

    # Exact unit lower-triangular inverse T = (I + A)^{-1} via nilpotent Neumann doubling (A^C == 0)
    eye = (offs_c[:, None] == offs_c[None, :]).to(tl.float32)
    t_inv = eye - a_mat
    p_pow = a_mat
    for _ in tl.static_range(1, LOG2_C):
        p_pow = tl.dot(p_pow, p_pow, input_precision="ieee")
        t_inv = tl.dot(t_inv, eye + p_pow, input_precision="ieee")

    t_bf16 = t_inv.to(tl.bfloat16)
    k_scaled = (k_c.to(tl.float32) * (beta_c * tl.exp(gamma_c))[:, None]).to(tl.bfloat16)
    v_scaled = (v_c.to(tl.float32) * beta_c[:, None]).to(tl.bfloat16)

    w_c = tl.dot(t_bf16, k_scaled).to(tl.bfloat16)
    u_c = tl.dot(t_bf16, v_scaled).to(tl.bfloat16)

    wu_base = pid * (CHUNK_C * 128) + offs_c[:, None] * 128 + offs_d
    tl.store(wy_w_ptr + wu_base, w_c)
    tl.store(wy_u_ptr + wu_base, u_c)


@triton.jit
def w06_gdn_recurrence_onchip_kernel(
    qkv_ptr,          # [B, H, S, 384] bf16
    wy_w_ptr,         # [B * H, num_chunks, C, 128] bf16
    wy_u_ptr,         # [B * H, num_chunks, C, 128] bf16
    gamma_ptr,        # [B * H, num_chunks, C] fp32
    s_state_ptr,      # [B, H, 128, 128] fp32 or bf16
    out_o_ptr,        # [B, H, S, 128] bf16
    S,
    NUM_CHUNKS: tl.constexpr,
    CHUNK_C: tl.constexpr,
    TILE_DV: tl.constexpr,
):
    bh = tl.program_id(0)
    dv_tile = tl.program_id(1)

    offs_k = tl.arange(0, 128)
    offs_v = dv_tile * TILE_DV + tl.arange(0, TILE_DV)
    offs_c = tl.arange(0, CHUNK_C)

    # Prologue: load persistent initial state S_0 [128, TILE_DV] into on-chip FP32 registers
    s_base = bh * (128 * 128) + offs_k[:, None] * 128 + offs_v[None, :]
    s_reg = tl.load(s_state_ptr + s_base).to(tl.float32)

    causal_m = offs_c[:, None] >= offs_c[None, :]

    for c in range(0, NUM_CHUNKS):
        seq_offs = c * CHUNK_C + offs_c
        mask_s = seq_offs < S
        chunk_pid = bh * NUM_CHUNKS + c

        gamma_c = tl.load(gamma_ptr + chunk_pid * CHUNK_C + offs_c)
        gamma_last = tl.load(gamma_ptr + chunk_pid * CHUNK_C + (CHUNK_C - 1))

        w_c = tl.load(wy_w_ptr + chunk_pid * (CHUNK_C * 128) + offs_c[:, None] * 128 + offs_k[None, :])
        u_c = tl.load(wy_u_ptr + chunk_pid * (CHUNK_C * 128) + offs_c[:, None] * 128 + offs_v[None, :])

        qkv_base = (bh * S + seq_offs[:, None]) * 384
        q_c = tl.load(qkv_ptr + qkv_base + offs_k[None, :], mask=mask_s[:, None], other=0.0).to(tl.bfloat16)
        k_c = tl.load(qkv_ptr + qkv_base + 128 + offs_k[None, :], mask=mask_s[:, None], other=0.0).to(tl.bfloat16)

        s_bf16 = s_reg.to(tl.bfloat16)
        v_new = u_c.to(tl.float32) - tl.dot(w_c, s_bf16)
        v_new_bf16 = v_new.to(tl.bfloat16)

        q_dec = (q_c.to(tl.float32) * tl.exp(gamma_c)[:, None]).to(tl.bfloat16)
        qk = tl.dot(q_c, tl.trans(k_c))
        diff_g = tl.where(causal_m, gamma_c[:, None] - gamma_c[None, :], 0.0)
        m_mat = tl.where(causal_m, tl.exp(diff_g) * qk, 0.0).to(tl.bfloat16)

        o_c = tl.dot(q_dec, s_bf16) + tl.dot(m_mat, v_new_bf16)
        o_base = (bh * S + seq_offs[:, None]) * 128 + offs_v[None, :]
        tl.store(out_o_ptr + o_base, o_c.to(tl.bfloat16), mask=mask_s[:, None])

        k_tilde = (k_c.to(tl.float32) * tl.exp(gamma_last - gamma_c)[:, None]).to(tl.bfloat16)
        s_reg = s_reg * tl.exp(gamma_last) + tl.dot(tl.trans(k_tilde), v_new_bf16)

    # Epilogue: write final recurrent state S_T back once
    tl.store(s_state_ptr + s_base, s_reg.to(s_state_ptr.dtype.element_ty))


@triton.jit
def w06_gdn_recurrence_hbm_materialize_kernel(
    qkv_ptr,          # [B, H, S, 384] bf16
    wy_w_ptr,         # [B * H, num_chunks, C, 128] bf16
    wy_u_ptr,         # [B * H, num_chunks, C, 128] bf16
    gamma_ptr,        # [B * H, num_chunks, C] fp32
    s_state_ptr,      # [B, H, 128, 128] fp32 or bf16
    s_hist_ptr,       # [B * H, num_chunks, 128, 128] bf16
    vnew_hist_ptr,    # [B * H, num_chunks, C, 128] bf16
    S,
    NUM_CHUNKS: tl.constexpr,
    CHUNK_C: tl.constexpr,
    TILE_DV: tl.constexpr,
):
    bh = tl.program_id(0)
    dv_tile = tl.program_id(1)

    offs_k = tl.arange(0, 128)
    offs_v = dv_tile * TILE_DV + tl.arange(0, TILE_DV)
    offs_c = tl.arange(0, CHUNK_C)

    s_base = bh * (128 * 128) + offs_k[:, None] * 128 + offs_v[None, :]
    s_reg = tl.load(s_state_ptr + s_base).to(tl.float32)

    for c in range(0, NUM_CHUNKS):
        seq_offs = c * CHUNK_C + offs_c
        mask_s = seq_offs < S
        chunk_pid = bh * NUM_CHUNKS + c

        gamma_c = tl.load(gamma_ptr + chunk_pid * CHUNK_C + offs_c)
        gamma_last = tl.load(gamma_ptr + chunk_pid * CHUNK_C + (CHUNK_C - 1))

        w_c = tl.load(wy_w_ptr + chunk_pid * (CHUNK_C * 128) + offs_c[:, None] * 128 + offs_k[None, :])
        u_c = tl.load(wy_u_ptr + chunk_pid * (CHUNK_C * 128) + offs_c[:, None] * 128 + offs_v[None, :])

        qkv_base = (bh * S + seq_offs[:, None]) * 384
        k_c = tl.load(qkv_ptr + qkv_base + 128 + offs_k[None, :], mask=mask_s[:, None], other=0.0).to(tl.bfloat16)

        s_bf16 = s_reg.to(tl.bfloat16)
        # Materialize pre-chunk state S_c to HBM workspace
        tl.store(s_hist_ptr + chunk_pid * (128 * 128) + offs_k[:, None] * 128 + offs_v[None, :], s_bf16)

        v_new = u_c.to(tl.float32) - tl.dot(w_c, s_bf16)
        v_new_bf16 = v_new.to(tl.bfloat16)
        tl.store(vnew_hist_ptr + chunk_pid * (CHUNK_C * 128) + offs_c[:, None] * 128 + offs_v[None, :], v_new_bf16)

        k_tilde = (k_c.to(tl.float32) * tl.exp(gamma_last - gamma_c)[:, None]).to(tl.bfloat16)
        s_reg = s_reg * tl.exp(gamma_last) + tl.dot(tl.trans(k_tilde), v_new_bf16)

    tl.store(s_state_ptr + s_base, s_reg.to(s_state_ptr.dtype.element_ty))


@triton.jit
def w06_gdn_parallel_chunk_out_kernel(
    qkv_ptr,          # [B, H, S, 384] bf16
    gamma_ptr,        # [B * H, num_chunks, C] fp32
    s_hist_ptr,       # [B * H, num_chunks, 128, 128] bf16
    vnew_hist_ptr,    # [B * H, num_chunks, C, 128] bf16
    out_o_ptr,        # [B, H, S, 128] bf16
    S,
    NUM_CHUNKS: tl.constexpr,
    CHUNK_C: tl.constexpr,
    TILE_DV: tl.constexpr,
):
    chunk_pid = tl.program_id(0)
    dv_tile = tl.program_id(1)
    bh = chunk_pid // NUM_CHUNKS
    c = chunk_pid % NUM_CHUNKS

    offs_k = tl.arange(0, 128)
    offs_v = dv_tile * TILE_DV + tl.arange(0, TILE_DV)
    offs_c = tl.arange(0, CHUNK_C)
    seq_offs = c * CHUNK_C + offs_c
    mask_s = seq_offs < S

    gamma_c = tl.load(gamma_ptr + chunk_pid * CHUNK_C + offs_c)
    s_c = tl.load(s_hist_ptr + chunk_pid * (128 * 128) + offs_k[:, None] * 128 + offs_v[None, :])
    v_new_c = tl.load(vnew_hist_ptr + chunk_pid * (CHUNK_C * 128) + offs_c[:, None] * 128 + offs_v[None, :])

    qkv_base = (bh * S + seq_offs[:, None]) * 384
    q_c = tl.load(qkv_ptr + qkv_base + offs_k[None, :], mask=mask_s[:, None], other=0.0).to(tl.bfloat16)
    k_c = tl.load(qkv_ptr + qkv_base + 128 + offs_k[None, :], mask=mask_s[:, None], other=0.0).to(tl.bfloat16)

    q_dec = (q_c.to(tl.float32) * tl.exp(gamma_c)[:, None]).to(tl.bfloat16)
    qk = tl.dot(q_c, tl.trans(k_c))
    causal_m = offs_c[:, None] >= offs_c[None, :]
    diff_g = tl.where(causal_m, gamma_c[:, None] - gamma_c[None, :], 0.0)
    m_mat = tl.where(causal_m, tl.exp(diff_g) * qk, 0.0).to(tl.bfloat16)

    o_c = tl.dot(q_dec, s_c) + tl.dot(m_mat, v_new_c)
    o_base = (bh * S + seq_offs[:, None]) * 128 + offs_v[None, :]
    tl.store(out_o_ptr + o_base, o_c.to(tl.bfloat16), mask=mask_s[:, None])


def run_w06_schedule(
    qkv: torch.Tensor,
    gb: torch.Tensor,
    s_state: torch.Tensor,
    out_o: torch.Tensor,
    scratch: Dict[str, torch.Tensor],
    chunk_c: int,
    hbm_state: bool,
) -> Tuple[Any, ...]:
    b, h, s, _ = qkv.shape
    num_chunks = s // chunk_c
    bh_total = b * h
    log2_c = int(round(math.log2(chunk_c)))
    tile_dv = 64

    ck0 = w06_gdn_wy_chunk_kernel[(bh_total * num_chunks,)](
        qkv,
        gb,
        scratch["wy_w"],
        scratch["wy_u"],
        scratch["gamma"],
        s,
        NUM_CHUNKS=num_chunks,
        CHUNK_C=chunk_c,
        LOG2_C=log2_c,
        num_warps=4,
        num_stages=1,
    )
    if not hbm_state:
        ck1 = w06_gdn_recurrence_onchip_kernel[(bh_total, 128 // tile_dv)](
            qkv,
            scratch["wy_w"],
            scratch["wy_u"],
            scratch["gamma"],
            s_state,
            out_o,
            s,
            NUM_CHUNKS=num_chunks,
            CHUNK_C=chunk_c,
            TILE_DV=tile_dv,
            num_warps=4,
            num_stages=1,
        )
        return (ck0, ck1)

    ck1 = w06_gdn_recurrence_hbm_materialize_kernel[(bh_total, 128 // tile_dv)](
        qkv,
        scratch["wy_w"],
        scratch["wy_u"],
        scratch["gamma"],
        s_state,
        scratch["s_hist"],
        scratch["vnew_hist"],
        s,
        NUM_CHUNKS=num_chunks,
        CHUNK_C=chunk_c,
        TILE_DV=tile_dv,
        num_warps=4,
        num_stages=1,
    )
    ck2 = w06_gdn_parallel_chunk_out_kernel[(bh_total * num_chunks, 128 // tile_dv)](
        qkv,
        scratch["gamma"],
        scratch["s_hist"],
        scratch["vnew_hist"],
        out_o,
        s,
        NUM_CHUNKS=num_chunks,
        CHUNK_C=chunk_c,
        TILE_DV=tile_dv,
        num_warps=4,
        num_stages=1,
    )
    return (ck0, ck1, ck2)


# ============================================================================
# W08: Multi-Head Latent Attention (MLA) Absorbed-Latent vs Materialized-KV
# Shapes: H_q = 32, d_c = 512, d_r = 64, d_nope = 128, d_v = 128
# ============================================================================
@triton.jit
def w08_split_kv_combine_kernel(
    part_o_ptr,       # [SPLIT_KV, TOTAL_ROWS, D] fp32
    lse_ptr,          # [SPLIT_KV, TOTAL_ROWS] fp32
    out_ptr,          # [TOTAL_ROWS, D] bf16
    TOTAL_ROWS,
    SPLIT_KV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    d_blk = tl.program_id(1)
    offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)

    m_max = -float("inf")
    for s in tl.static_range(0, SPLIT_KV):
        lse_s = tl.load(lse_ptr + s * TOTAL_ROWS + row)
        m_max = tl.maximum(m_max, lse_s)

    denom = 0.0
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for s in tl.static_range(0, SPLIT_KV):
        lse_s = tl.load(lse_ptr + s * TOTAL_ROWS + row)
        w = tl.where(m_max > -1e30, tl.exp(lse_s - m_max), 0.0)
        denom += w
        po = tl.load(part_o_ptr + (s * TOTAL_ROWS + row) * D + offs_d)
        acc += w * po

    out_val = acc / tl.maximum(denom, 1e-20)
    tl.store(out_ptr + row * D + offs_d, out_val.to(tl.bfloat16))


# Absorbed-Latent Attention Kernel:
# Packs all 32 query heads of one (b, q_pos) token into [32, 512+64] so shared C_KV & K_pe are read ONCE across 32 heads!
@triton.jit
def w08_mla_absorbed_attn_kernel(
    q_abs_ptr,        # [B, Sq, 32, 512] bf16
    q_full_ptr,       # [B, Sq, 32, 192] bf16 (Q_pe is [..., 128:192])
    ckv_ptr,          # [B, Skv, 512] bf16
    kpe_ptr,          # [B, Skv, 64] bf16
    out_or_part_ptr,  # [B, Sq, 32, 512] bf16 if SPLIT_KV==1 else [SPLIT_KV, B*Sq*32, 512] fp32
    lse_ptr,          # [SPLIT_KV, B*Sq*32] fp32 (unused if SPLIT_KV==1)
    Sq,
    Skv,
    sm_scale,
    IS_CAUSAL: tl.constexpr,
    SPLIT_KV: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    bq = tl.program_id(0)
    sk_id = tl.program_id(1)
    b = bq // Sq
    q_pos = bq % Sq

    offs_h = tl.arange(0, 32)
    offs_r = tl.arange(0, 64)
    offs_d128 = tl.arange(0, 128)

    # Load Q_pe [32, 64] once
    qpe_base = (bq * 32 + offs_h[:, None]) * 192 + 128 + offs_r[None, :]
    q_pe = tl.load(q_full_ptr + qpe_base).to(tl.bfloat16)

    q_abs_row_base = (bq * 32 + offs_h[:, None]) * 512
    q0 = tl.load(q_abs_ptr + q_abs_row_base + 0 + offs_d128[None, :]).to(tl.bfloat16)
    q1 = tl.load(q_abs_ptr + q_abs_row_base + 128 + offs_d128[None, :]).to(tl.bfloat16)
    q2 = tl.load(q_abs_ptr + q_abs_row_base + 256 + offs_d128[None, :]).to(tl.bfloat16)
    q3 = tl.load(q_abs_ptr + q_abs_row_base + 384 + offs_d128[None, :]).to(tl.bfloat16)

    kv_per_split = tl.cdiv(Skv, SPLIT_KV)
    k_start = sk_id * kv_per_split
    k_end = tl.minimum(Skv, k_start + kv_per_split)
    if IS_CAUSAL:
        max_kv = (Skv - Sq) + q_pos
        k_end = tl.minimum(k_end, max_kv + 1)

    m_i = tl.full((32,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((32,), dtype=tl.float32)
    acc0 = tl.zeros((32, 128), dtype=tl.float32)
    acc1 = tl.zeros((32, 128), dtype=tl.float32)
    acc2 = tl.zeros((32, 128), dtype=tl.float32)
    acc3 = tl.zeros((32, 128), dtype=tl.float32)

    ckv_b_base = b * Skv * 512
    kpe_b_base = b * Skv * 64

    for k0 in range(k_start, k_end, BLOCK_N):
        offs_n = k0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < k_end

        k_pe = tl.load(kpe_ptr + kpe_b_base + offs_n[:, None] * 64 + offs_r[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        c0 = tl.load(ckv_ptr + ckv_b_base + offs_n[:, None] * 512 + 0 + offs_d128[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        c1 = tl.load(ckv_ptr + ckv_b_base + offs_n[:, None] * 512 + 128 + offs_d128[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        c2 = tl.load(ckv_ptr + ckv_b_base + offs_n[:, None] * 512 + 256 + offs_d128[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        c3 = tl.load(ckv_ptr + ckv_b_base + offs_n[:, None] * 512 + 384 + offs_d128[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)

        qk = tl.dot(q_pe, tl.trans(k_pe))
        qk += tl.dot(q0, tl.trans(c0))
        qk += tl.dot(q1, tl.trans(c1))
        qk += tl.dot(q2, tl.trans(c2))
        qk += tl.dot(q3, tl.trans(c3))
        qk = qk * sm_scale
        qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

        p_bf16 = p.to(tl.bfloat16)
        alpha_col = alpha[:, None]
        acc0 = acc0 * alpha_col + tl.dot(p_bf16, c0)
        acc1 = acc1 * alpha_col + tl.dot(p_bf16, c1)
        acc2 = acc2 * alpha_col + tl.dot(p_bf16, c2)
        acc3 = acc3 * alpha_col + tl.dot(p_bf16, c3)

    total_rows = tl.num_programs(0) * 32
    inv_l = 1.0 / tl.maximum(l_i, 1e-20)
    inv_l_col = inv_l[:, None]

    if SPLIT_KV == 1:
        out_base = (bq * 32 + offs_h[:, None]) * 512
        tl.store(out_or_part_ptr + out_base + 0 + offs_d128[None, :], (acc0 * inv_l_col).to(tl.bfloat16))
        tl.store(out_or_part_ptr + out_base + 128 + offs_d128[None, :], (acc1 * inv_l_col).to(tl.bfloat16))
        tl.store(out_or_part_ptr + out_base + 256 + offs_d128[None, :], (acc2 * inv_l_col).to(tl.bfloat16))
        tl.store(out_or_part_ptr + out_base + 384 + offs_d128[None, :], (acc3 * inv_l_col).to(tl.bfloat16))
    else:
        has_valid = l_i > 0.0
        lse_val = tl.where(has_valid, m_i + tl.log(tl.maximum(l_i, 1e-20)), -float("inf"))
        row_ids = bq * 32 + offs_h
        tl.store(lse_ptr + sk_id * total_rows + row_ids, lse_val)
        part_base = (sk_id * total_rows + row_ids[:, None]) * 512
        tl.store(out_or_part_ptr + part_base + 0 + offs_d128[None, :], acc0 * inv_l_col)
        tl.store(out_or_part_ptr + part_base + 128 + offs_d128[None, :], acc1 * inv_l_col)
        tl.store(out_or_part_ptr + part_base + 256 + offs_d128[None, :], acc2 * inv_l_col)
        tl.store(out_or_part_ptr + part_base + 384 + offs_d128[None, :], acc3 * inv_l_col)


# Materialized-KV FlashAttention Kernel (for Sq >= 16: tiles BLOCK_M along Sq per head)
@triton.jit
def w08_mla_materialized_flash_prefill_kernel(
    q_ptr,            # [B, Sq, 32, 192] bf16
    kv_mat_ptr,       # [B, Skv, 32, 256] bf16 (K_nope: 0..128, V: 128..256)
    kpe_ptr,          # [B, Skv, 64] bf16
    out_ptr,          # [B, Sq, 32, 128] bf16
    Sq,
    Skv,
    sm_scale,
    IS_CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // 32
    h = bh % 32

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < Sq
    offs_d = tl.arange(0, 128)
    offs_r = tl.arange(0, 64)

    q_base = ((b * Sq + offs_m[:, None]) * 32 + h) * 192
    q_nope = tl.load(q_ptr + q_base + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
    q_pe = tl.load(q_ptr + q_base + 128 + offs_r[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)

    k_end = Skv
    if IS_CAUSAL:
        max_q = tl.minimum(Sq - 1, pid_m * BLOCK_M + BLOCK_M - 1)
        k_end = tl.minimum(Skv, (Skv - Sq) + max_q + 1)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, 128), dtype=tl.float32)

    kv_b_base = b * Skv * 32 * 256 + h * 256
    kpe_b_base = b * Skv * 64

    for k0 in range(0, k_end, BLOCK_N):
        offs_n = k0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < k_end

        kv_offs = kv_b_base + offs_n[:, None] * (32 * 256)
        k_nope = tl.load(kv_mat_ptr + kv_offs + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        v_mat = tl.load(kv_mat_ptr + kv_offs + 128 + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
        k_pe = tl.load(kpe_ptr + kpe_b_base + offs_n[:, None] * 64 + offs_r[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)

        qk = (tl.dot(q_nope, tl.trans(k_nope)) + tl.dot(q_pe, tl.trans(k_pe))) * sm_scale
        if IS_CAUSAL:
            causal_ok = ((Skv - Sq) + offs_m[:, None]) >= offs_n[None, :]
            qk = tl.where(causal_ok & mask_n[None, :], qk, -float("inf"))
        else:
            qk = tl.where(mask_n[None, :], qk, -float("inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_mat)

    acc = acc / tl.maximum(l_i[:, None], 1e-20)
    out_base = ((b * Sq + offs_m[:, None]) * 32 + h) * 128 + offs_d[None, :]
    tl.store(out_ptr + out_base, acc.to(tl.bfloat16), mask=mask_m[:, None])


# Materialized-KV Decode/Small-Sq Kernel (Sq < 16, e.g. Sq=1 or 4, with SPLIT_KV in {1, 4}):
# Reads per-head decompressed KV_mat [B, Skv, 32, 256] + K_pe [B, Skv, 64] per (b, h, q_pos)
@triton.jit
def w08_mla_materialized_decode_kernel(
    q_ptr,            # [B, Sq, 32, 192] bf16
    kv_mat_ptr,       # [B, Skv, 32, 256] bf16
    kpe_ptr,          # [B, Skv, 64] bf16
    out_or_part_ptr,  # [B, Sq, 32, 128] bf16 if SPLIT_KV==1 else [SPLIT_KV, B*Sq*32, 128] fp32
    lse_ptr,          # [SPLIT_KV, B*Sq*32] fp32
    Sq,
    Skv,
    sm_scale,
    SPLIT_KV: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row_id = tl.program_id(0)   # 0 .. B * Sq * 32 - 1
    sk_id = tl.program_id(1)
    h = row_id % 32
    bq = row_id // 32
    b = bq // Sq

    offs_d = tl.arange(0, 128)
    offs_r = tl.arange(0, 64)

    q_nope = tl.load(q_ptr + row_id * 192 + offs_d).to(tl.float32)
    q_pe = tl.load(q_ptr + row_id * 192 + 128 + offs_r).to(tl.float32)

    kv_per_split = tl.cdiv(Skv, SPLIT_KV)
    k_start = sk_id * kv_per_split
    k_end = tl.minimum(Skv, k_start + kv_per_split)

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros((128,), dtype=tl.float32)

    kv_bh_base = b * Skv * (32 * 256) + h * 256
    kpe_b_base = b * Skv * 64

    for k0 in range(k_start, k_end, BLOCK_N):
        offs_n = k0 + tl.arange(0, BLOCK_N)
        mask_n = offs_n < k_end

        kv_offs = kv_bh_base + offs_n[:, None] * (32 * 256)
        k_nope = tl.load(kv_mat_ptr + kv_offs + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        v_mat = tl.load(kv_mat_ptr + kv_offs + 128 + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        k_pe = tl.load(kpe_ptr + kpe_b_base + offs_n[:, None] * 64 + offs_r[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)

        scores = (tl.sum(k_nope * q_nope[None, :], axis=1) + tl.sum(k_pe * q_pe[None, :], axis=1)) * sm_scale
        scores = tl.where(mask_n, scores, -float("inf"))

        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new
        acc = acc * alpha + tl.sum(p[:, None] * v_mat, axis=0)

    inv_l = 1.0 / tl.maximum(l_i, 1e-20)
    total_rows = tl.num_programs(0)
    if SPLIT_KV == 1:
        tl.store(out_or_part_ptr + row_id * 128 + offs_d, (acc * inv_l).to(tl.bfloat16))
    else:
        lse_val = tl.where(l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-20)), -float("inf"))
        tl.store(lse_ptr + sk_id * total_rows + row_id, lse_val)
        tl.store(out_or_part_ptr + (sk_id * total_rows + row_id) * 128 + offs_d, acc * inv_l)


def run_w08_absorbed(
    q: torch.Tensor,
    ckv: torch.Tensor,
    kpe: torch.Tensor,
    w_uk: torch.Tensor,
    w_uv: torch.Tensor,
    out_o: torch.Tensor,
    scratch: Dict[str, torch.Tensor],
    is_causal: bool,
    split_kv: int,
) -> Tuple[Any, ...]:
    b, sq, hq, _ = q.shape
    skv = ckv.shape[1]
    bsq = b * sq
    sm_scale = 1.0 / math.sqrt(192.0)

    # 1. Q_nope absorb projection: [32, B*Sq, 128] x [32, 128, 512] -> [32, B*Sq, 512] (strided views, zero copy!)
    q_nope_view = q[..., :128].view(bsq, hq, 128).transpose(0, 1)
    q_abs = scratch["q_abs"]  # [B*Sq, 32, 512]
    torch.bmm(q_nope_view, w_uk, out=q_abs.transpose(0, 1))

    # 2. Absorbed latent online attention over compressed C_KV + K_pe
    o_lat = scratch["o_lat"]  # [B*Sq, 32, 512]
    if split_kv == 1:
        ck_attn = w08_mla_absorbed_attn_kernel[(bsq, 1)](
            q_abs, q, ckv, kpe, o_lat, scratch["lse_dummy"],
            sq, skv, sm_scale, IS_CAUSAL=is_causal, SPLIT_KV=1, BLOCK_N=32, num_warps=4, num_stages=1
        )
        cks = (ck_attn,)
    else:
        ck_attn = w08_mla_absorbed_attn_kernel[(bsq, split_kv)](
            q_abs, q, ckv, kpe, scratch["part_lat"], scratch["lse_lat"],
            sq, skv, sm_scale, IS_CAUSAL=is_causal, SPLIT_KV=split_kv, BLOCK_N=32, num_warps=4, num_stages=1
        )
        ck_comb = w08_split_kv_combine_kernel[(bsq * hq, 512 // 128)](
            scratch["part_lat"], scratch["lse_lat"], o_lat,
            bsq * hq, SPLIT_KV=split_kv, D=512, BLOCK_D=128, num_warps=2, num_stages=1
        )
        cks = (ck_attn, ck_comb)

    # 3. Output latent projection: [32, B*Sq, 512] x [32, 512, 128] -> [32, B*Sq, 128] (strided view, zero copy!)
    torch.bmm(o_lat.transpose(0, 1), w_uv, out=out_o.view(bsq, hq, 128).transpose(0, 1))
    return cks


def run_w08_materialized(
    q: torch.Tensor,
    ckv: torch.Tensor,
    kpe: torch.Tensor,
    w_uk_uv_packed: torch.Tensor,  # [512, 32 * 256] bf16
    out_o: torch.Tensor,
    scratch: Dict[str, torch.Tensor],
    is_causal: bool,
    split_kv: int,
) -> Tuple[Any, ...]:
    b, sq, hq, _ = q.shape
    skv = ckv.shape[1]
    sm_scale = 1.0 / math.sqrt(192.0)

    # 1. Materialize full per-head K_nope (128) + V (128) into HBM workspace [B, Skv, 32, 256]
    kv_mat = scratch["kv_mat"]
    torch.matmul(ckv.view(b * skv, 512), w_uk_uv_packed, out=kv_mat.view(b * skv, hq * 256))

    # 2. FlashAttention over smaller d_qk=192, d_v=128
    if sq >= 16:
        block_m = 64 if sq >= 64 else 16
        ck_fl = w08_mla_materialized_flash_prefill_kernel[(triton.cdiv(sq, block_m), b * hq)](
            q, kv_mat, kpe, out_o,
            sq, skv, sm_scale, IS_CAUSAL=is_causal, BLOCK_M=block_m, BLOCK_N=32, num_warps=4, num_stages=2
        )
        return (ck_fl,)

    total_rows = b * sq * hq
    if split_kv == 1:
        ck_dec = w08_mla_materialized_decode_kernel[(total_rows, 1)](
            q, kv_mat, kpe, out_o, scratch["lse_dummy"],
            sq, skv, sm_scale, SPLIT_KV=1, BLOCK_N=32, num_warps=4, num_stages=1
        )
        return (ck_dec,)

    ck_dec = w08_mla_materialized_decode_kernel[(total_rows, split_kv)](
        q, kv_mat, kpe, scratch["part_mat"], scratch["lse_mat"],
        sq, skv, sm_scale, SPLIT_KV=split_kv, BLOCK_N=32, num_warps=4, num_stages=1
    )
    ck_comb = w08_split_kv_combine_kernel[(total_rows, 1)](
        scratch["part_mat"], scratch["lse_mat"], out_o,
        total_rows, SPLIT_KV=split_kv, D=128, BLOCK_D=128, num_warps=2, num_stages=1
    )
    return (ck_dec, ck_comb)
