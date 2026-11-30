"""20 行级 PyTorch 参考函数示例 3：不规则稀疏嵌入收集与热点原子散射累加。"""

import torch.nn.functional as F


def jagged_gather_hot_scatter_ref(embed_table, gather_ids, dst_buckets, scatter_ids, scale):
    gathered = F.embedding(gather_ids, embed_table)
    scaled = gathered * scale
    return dst_buckets.index_add(0, scatter_ids, scaled)
