"""20 行级 PyTorch 参考函数示例 2：残差相加 + RMSNorm + SwiGLU 前馈门控激活。"""

import torch
import torch.nn.functional as F


def residual_rmsnorm_swiglu_ref(x, residual, norm_weight, w_gate, w_up, w_down):
    h = x + residual
    var = h.pow(2).mean(dim=-1, keepdim=True)
    h_norm = h * torch.rsqrt(var + 1e-6) * norm_weight
    gate = F.linear(h_norm, w_gate)
    up = F.linear(h_norm, w_up)
    act = F.silu(gate) * up
    return F.linear(act, w_down)
