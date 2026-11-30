import torch
import torch.nn.functional as F


def residual_mla_softcap_ref(
    x, residual, in_norm_w,
    w_dq, q_norm_w, w_uq,
    w_dkv, kv_norm_w, w_ukv,
    cos, sin, attn_mask, w_o,
):
    B, S, _ = x.shape
    H, d_nope, d_rope, d_v = 16, 128, 64, 128
    d_c_kv = kv_norm_w.shape[0]

    # Residual + Pre-RMSNorm
    h = x + residual
    h_norm = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * in_norm_w

    # Query 低秩压缩 -> 潜在空间 RMSNorm -> 升维并拆分为 nope / rope
    c_q = F.linear(h_norm, w_dq)
    c_q = c_q * torch.rsqrt(c_q.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * q_norm_w
    q = F.linear(c_q, w_uq).view(B, S, H, d_nope + d_rope).transpose(1, 2)
    q_nope, q_pe = torch.split(q, [d_nope, d_rope], dim=-1)

    # KV 联合低秩压缩 -> 拆分共享 k_pe -> c_kv RMSNorm -> 升维并拆分为 k_nope / v
    kv_comp = F.linear(h_norm, w_dkv)
    c_kv, k_pe = torch.split(kv_comp, [d_c_kv, d_rope], dim=-1)
    c_kv = c_kv * torch.rsqrt(c_kv.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * kv_norm_w
    kv = F.linear(c_kv, w_ukv).view(B, S, H, d_nope + d_v).transpose(1, 2)
    k_nope, v = torch.split(kv, [d_nope, d_v], dim=-1)

    # 解耦 RoPE（单头 k_pe 广播至 H 个头）并拼接非对称 Q/K
    q_pe1, q_pe2 = q_pe.chunk(2, dim=-1)
    q_pe = q_pe * cos + torch.cat((-q_pe2, q_pe1), dim=-1) * sin
    k_pe = k_pe.unsqueeze(1)
    k_pe1, k_pe2 = k_pe.chunk(2, dim=-1)
    k_pe = (k_pe * cos + torch.cat((-k_pe2, k_pe1), dim=-1) * sin).expand(-1, H, -1, -1)
    q_full = torch.cat((q_nope, q_pe), dim=-1)
    k_full = torch.cat((k_nope, k_pe), dim=-1)

    # 非对称 Attention、Logit Softcap 和输出投影
    scores = torch.matmul(q_full, k_full.transpose(-2, -1)) * ((d_nope + d_rope) ** -0.5)
    scores = 50.0 * torch.tanh(scores / 50.0) + attn_mask
    probs = F.softmax(scores, dim=-1)
    ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, S, H * d_v)
    return F.linear(ctx, w_o)
