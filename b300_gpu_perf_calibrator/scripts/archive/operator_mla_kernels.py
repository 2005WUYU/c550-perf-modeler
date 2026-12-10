"""C550 BF16 kernels for the supplied residual MLA with shared positional keys and a broadcast mask."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def rotary_cat(
    base,
    pe,
    cos,
    sin,
    out,
    H: tl.constexpr,
    S: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
    BS: tl.constexpr,
    HS: tl.constexpr,
    SS: tl.constexpr,
    DS: tl.constexpr,
    PB: tl.constexpr,
    PH: tl.constexpr,
    PS: tl.constexpr,
    PD: tl.constexpr,
    TOTAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    d = i % (N + R)
    row = i // (N + R)
    s = row % S
    h = (row // S) % H
    b = row // (H * S)
    plain = tl.load(base + b * BS + h * HS + s * SS + d * DS, (i < TOTAL) & (d < N), 0)
    r = tl.maximum(d - N, 0)
    addr = b * PB + h * PH + s * PS
    valid = (i < TOTAL) & (d >= N)
    same = tl.load(pe + addr + r * PD, valid, 0).to(tl.float32)
    cross = tl.load(pe + addr + ((r + R // 2) % R) * PD, valid, 0).to(tl.float32)
    c = tl.load(cos + s * R + r, valid, 0).to(tl.float32)
    sn = tl.load(sin + s * R + r, valid, 0).to(tl.float32)
    first = (same * c).to(tl.bfloat16).to(tl.float32)
    second = (tl.where(r < R // 2, -cross, cross) * sn).to(tl.bfloat16).to(tl.float32)
    tl.store(out + i, tl.where(d < N, plain, (first + second).to(tl.bfloat16)), i < TOTAL)


def rotary_pair(base, pe, cos, sin):
    batch, heads, seq, nope = base.shape
    rope = pe.shape[-1]
    out = base.new_empty((batch, heads, seq, nope + rope))
    # A singleton K head is broadcast, with no expanded intermediate allocation.
    pe = pe.expand(batch, heads, seq, rope)
    rotary_cat[(triton.cdiv(out.numel(), 256),)](
        base,
        pe,
        cos,
        sin,
        out,
        heads,
        seq,
        nope,
        rope,
        *base.stride(),
        *pe.stride(),
        out.numel(),
        256,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def multiply_add(score, mask, out, M: tl.constexpr, ELEMS: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    val = tl.load(score + offset, offset < ELEMS, 0).to(tl.float32)
    add = tl.load(mask + offset % M, offset < ELEMS, 0).to(tl.float32)
    prod = (val * 50.0).to(tl.bfloat16).to(tl.float32)
    tl.store(out + offset, (prod + add).to(tl.bfloat16), offset < ELEMS)


def add_mask(score, mask):
    out = torch.empty_like(score)
    multiply_add[(triton.cdiv(out.numel(), 256),)](
        score, mask, out, mask.numel(), out.numel(), 256, enable_fp_fusion=False
    )
    return out


@triton.jit
def lookup_mask(score, table, mask, out, MASK_SIZE: tl.constexpr, TOTAL: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(score + i, i < TOTAL, 0).to(tl.uint16, bitcast=True).to(tl.int32)
    value = tl.load(table + x).to(tl.float32)
    bias = tl.load(mask + i % MASK_SIZE, i < TOTAL, 0).to(tl.float32)
    tl.store(out + i, value + bias, i < TOTAL)


def softcap_table(width):
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16)
    values = bits.view(torch.bfloat16)
    return 50.0 * torch.tanh((values * (width**-0.5)) / 50.0)


def table_mask(score, mask, table):
    out = torch.empty_like(score)
    lookup_mask[(triton.cdiv(out.numel(), 256),)](score, table, mask, out, mask.numel(), out.numel(), 256)
    return out


@triton.jit
def normalize_score_rows(
    raw,
    bias,
    table,
    out,
    S: tl.constexpr,
    Q: tl.constexpr,
    SCALE: tl.constexpr,
    USE_TABLE: tl.constexpr,
    WRITE_LOGITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < S
    x = tl.load(raw + row * S + col, valid, 0)
    if USE_TABLE:
        value = tl.load(table + x.to(tl.uint16, bitcast=True).to(tl.int32)).to(tl.float32)
    else:
        scaled = (x.to(tl.float32) * SCALE).to(tl.bfloat16).to(tl.float32)
        capped = (scaled / 50.0).to(tl.bfloat16).to(tl.float32)
        activated = libdevice.tanh(capped).to(tl.bfloat16).to(tl.float32)
        value = (50.0 * activated).to(tl.bfloat16).to(tl.float32)
    mask = tl.load(bias + (row % Q) * S + col, valid, 0).to(tl.float32)
    logit = tl.where(valid, (value + mask).to(tl.bfloat16).to(tl.float32), -float("inf"))
    if WRITE_LOGITS:
        tl.store(out + row * S + col, logit, valid)
    else:
        numer = tl.exp(logit - tl.max(logit, axis=0))
        tl.store(out + row * S + col, numer / tl.sum(numer, axis=0), valid)


def normalize_rows(raw, bias, table, width, use_table, write_logits=False):
    out = torch.empty_like(raw)
    q, s = raw.shape[-2:]
    normalize_score_rows[(raw.numel() // s,)](
        raw,
        bias,
        table,
        out,
        s,
        q,
        width**-0.5,
        use_table,
        write_logits,
        triton.next_power_of_2(s),
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def rms_rows(
    x,
    residual,
    weight,
    out,
    WIDTH: tl.constexpr,
    PITCH: tl.constexpr,
    ADD_RESIDUAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < WIDTH
    h = tl.load(x + row * PITCH + col, valid, 0).to(tl.float32)
    if ADD_RESIDUAL:
        r = tl.load(residual + row * WIDTH + col, valid, 0).to(tl.float32)
        h = (h + r).to(tl.bfloat16).to(tl.float32)
    square = (h * h).to(tl.bfloat16).to(tl.float32)
    mean = (tl.sum(square, axis=0) / WIDTH).to(tl.bfloat16).to(tl.float32)
    reg = (mean + 1.0e-6).to(tl.bfloat16).to(tl.float32)
    scale = libdevice.rsqrt(reg).to(tl.bfloat16).to(tl.float32)
    value = (h * scale).to(tl.bfloat16).to(tl.float32)
    w = tl.load(weight + col, valid, 0).to(tl.float32)
    tl.store(out + row * WIDTH + col, value * w, valid)


def rms(x, weight, residual=None):
    width = x.shape[-1]
    out = x.new_empty(x.shape)
    rms_rows[(x.numel() // width,)](
        x,
        x if residual is None else residual,
        weight,
        out,
        width,
        x.stride(-2),
        residual is not None,
        triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def small_tanh(z):
    # Coefficients, operation order, and the threshold are from the target
    # LLVM definition of mc_math_func_tanhf in the captured device binary.
    square = z * z
    p = tl.fma(square, 0.01573968306183815, -0.05230396240949631)
    p = tl.fma(p, square, 0.13315297663211823)
    p = tl.fma(p, square, -0.33332768082618713)
    p = tl.fma(p, square, 0.0)
    return tl.fma(p, z, z)


@triton.jit
def score_math(x, bias, dst, TOTAL:tl.constexpr, MASK:tl.constexpr, SCALE:tl.constexpr,
               RECIP:tl.constexpr, COHERENT:tl.constexpr, MODE:tl.constexpr, BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    value=tl.load(x+i,i<TOTAL,0).to(tl.float32)
    if MODE != 2:
        if MODE == 0:
            value=(value*SCALE).to(tl.bfloat16).to(tl.float32)
        if RECIP:
            z=(value * (1.0/50.0)).to(tl.bfloat16).to(tl.float32)
        else:
            z=(value / 50.0).to(tl.bfloat16).to(tl.float32)
    else:
        z=value
    if MODE != 1:
        if COHERENT:
            # NaNs and tiles containing any point outside the library polynomial
            # interval use the complete library routine.
            if tl.sum((~(tl.abs(z)<0.6000000238418579)).to(tl.int32),0)==0:
                y=small_tanh(z)
            else:
                y=libdevice.tanh(z)
        else:
            y=libdevice.tanh(z)
        y=y.to(tl.bfloat16).to(tl.float32)
        if MODE == 0:
            a=tl.load(bias+i%MASK,i<TOTAL,0).to(tl.float32)
            y=(50.0*y).to(tl.bfloat16).to(tl.float32)+a
    else:
        y=z
    tl.store(dst+i,y,i<TOTAL)


def optimized_score_logits(dots, mask, width):
    """Keep every BF16 rounding point; dispatch the complete tanh on mixed-range tiles."""
    out = torch.empty_like(dots)
    block = 1024
    score_math[(triton.cdiv(out.numel(), block),)](
        dots, mask, out, out.numel(), mask.numel(), width**-0.5,
        True, True, 0, block, num_warps=4, enable_fp_fusion=False)
    return out


def residual_mla_softcap(
    x,
    residual,
    in_norm_w,
    w_dq,
    q_norm_w,
    w_uq,
    w_dkv,
    kv_norm_w,
    w_ukv,
    cos,
    sin,
    attn_mask,
    w_o,
    *,
    heads=16,
    fused_norm=True,
    optimized_score=True,
):
    """Compute a dense prefill with contiguous BF16 inputs, sequence-position RoPE and a shared additive mask."""
    batch, seq, _ = x.shape
    rope = cos.shape[-1]
    qk_width = w_uq.shape[0] // heads
    plain = qk_width - rope
    values = w_o.shape[-1] // heads

    def norm(h, weight):
        return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1.0e-6) * weight

    pre = rms(x, in_norm_w, residual) if fused_norm else norm(x + residual, in_norm_w)
    latent_norm = rms if fused_norm else norm
    cq = latent_norm(F.linear(pre, w_dq), q_norm_w)
    q = F.linear(cq, w_uq).view(batch, seq, heads, qk_width).transpose(1, 2)
    cqk, pos = F.linear(pre, w_dkv).split([kv_norm_w.numel(), rope], dim=-1)
    kv = F.linear(latent_norm(cqk, kv_norm_w), w_ukv)
    kv = kv.view(batch, seq, heads, plain + values).transpose(1, 2)
    q_nope, q_pos = q.split([plain, rope], dim=-1)
    k_nope, v = kv.split([plain, values], dim=-1)
    q = rotary_pair(q_nope, q_pos, cos, sin)
    k = rotary_pair(k_nope, pos.unsqueeze(1), cos, sin)

    dots = torch.matmul(q, k.transpose(-2, -1))
    # The arithmetic variant has no lookup table; its table pointer is unused.
    logits = (optimized_score_logits(dots, attn_mask, qk_width) if optimized_score else
              normalize_rows(dots, attn_mask, dots, qk_width, use_table=False, write_logits=True))
    probs = F.softmax(logits, dim=-1)
    ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(batch, seq, heads * values)
    return F.linear(ctx, w_o)
