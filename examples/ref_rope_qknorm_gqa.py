"""20 行级 PyTorch 参考函数示例 1：融合 QK-RMSNorm + RoPE + GQA 分组查询注意力。"""

import math
import torch
import torch.nn.functional as F


def fused_rope_qknorm_gqa_ref(q, k, v, q_weight, k_weight, cos, sin):
    q = F.rms_norm(q, (q.size(-1),), q_weight)
    k = F.rms_norm(k, (k.size(-1),), k_weight)
    q1, q2 = q.chunk(2, dim=-1)
    k1, k2 = k.chunk(2, dim=-1)
    q_rot = torch.cat([-q2, q1], dim=-1)
    k_rot = torch.cat([-k2, k1], dim=-1)
    q = q * cos + q_rot * sin
    k = k * cos + k_rot * sin
    k_exp = k.repeat_interleave(q.size(1) // k.size(1), dim=1)
    v_exp = v.repeat_interleave(q.size(1) // v.size(1), dim=1)
    scores = torch.matmul(q, k_exp.transpose(-2, -1)) * (1.0 / math.sqrt(q.size(-1)))
    probs = F.softmax(scores, dim=-1)
    return torch.matmul(probs, v_exp)
