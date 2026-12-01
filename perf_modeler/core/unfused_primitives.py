"""未融合参考模型基础原语计数与图展开上下文模块 (Unfused Primitives & Build Context)。

本模块提供声明式未融合执行图展开所需的张量/坐标轴/边上下文管理、跨阶段边重定向与基础 SIMT 拆核计数，
不包含任何算子名称或特定目录张量/坐标轴字符串字面量。
"""

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

from ..schemas.kernel_schema import (
    AxisSpec,
    TensorContract,
    TensorEdge,
)
from ..schemas.types import DType


@dataclass
class UnfusedBuildContext:
    """未融合参考计算图展开过程中的张量、坐标轴、边与分块覆盖上下文。"""

    tmap: Dict[str, TensorContract]
    tensors: List[TensorContract]
    axes: List[AxisSpec]
    axis_map: Dict[str, AxisSpec]
    edges: List[TensorEdge]
    tile_overrides: Dict[str, int]
    mul_dt_override: Optional[DType] = None
    pipeline_stages_override: Optional[int] = None
    cu_count: int = 104
    l2_cache_total_bytes: int = 8 * 1024 * 1024

    def add_aux_tensor(self, tensor: TensorContract) -> None:
        self.tensors = [x for x in self.tensors if x.name != tensor.name] + [tensor]
        self.tmap[tensor.name] = tensor

    def add_axis(self, axis: AxisSpec, tile: int) -> None:
        self.axis_map[axis.name] = axis
        self.axes = [x for x in self.axes if x.name != axis.name] + [axis]
        self.tile_overrides[axis.name] = tile

    def ensure_axis_tile(self, ax_name: str, tile_val: int) -> None:
        if ax_name not in self.axis_map:
            return
        cur = self.axis_map[ax_name]
        if tile_val not in cur.tile_candidates:
            merged = tuple(sorted(set(cur.tile_candidates + (tile_val,))))
            self.axis_map[ax_name] = replace(cur, tile_candidates=merged)
            self.axes = [self.axis_map[a.name] for a in self.axes]
        self.tile_overrides[ax_name] = tile_val


def redirect_stage_edges(
    edges: List[TensorEdge],
    old_stage_id: str,
    new_first_id: str,
    new_last_id: str,
) -> List[TensorEdge]:
    """将原指向被拆分阶段的输入/输出张量边重定向至展开子序列的首尾阶段，移除原阶段自环边。"""
    out: List[TensorEdge] = []
    for edge in edges:
        if edge.src_stage_id == old_stage_id and edge.dst_stage_id == old_stage_id:
            continue
        src = new_last_id if edge.src_stage_id == old_stage_id else edge.src_stage_id
        dst = new_first_id if edge.dst_stage_id == old_stage_id else edge.dst_stage_id
        out.append(replace(edge, src_stage_id=src, dst_stage_id=dst))
    return out


def count_elementary_simt_passes(
    ops: Dict[str, float],
    has_aux_weight: bool,
    num_read_sources: int = 1,
) -> Tuple[int, bool]:
    """根据输入源数量与硬件原语组合推导未融合模式下拆分的独立逐元素内核数及是否为跨步重排。"""
    n_sfu = sum(v for k, v in ops.items() if k.startswith("sfu"))
    n_arith = sum(
        v
        for k, v in ops.items()
        if k in {"vfma_f32", "vfma_auto", "valu_f32", "vfma_f16x2", "vfma_bf16x2"}
    )
    n_int = sum(v for k, v in ops.items() if k in {"ialu_u32", "imad_u32"})
    n_cvt = ops.get("cvt", 0.0)

    if 3.0 <= n_int < 6.0 and n_sfu == 0.0 and n_arith == 0.0 and not has_aux_weight:
        return 1, True

    if n_int >= 6.0 and n_sfu == 0.0 and n_arith <= 1.0 and not has_aux_weight:
        return min(7, max(2, int(round(n_int * 0.55)))), False

    if "sfu_trig" in ops:
        k_act, absorbed_arith = 2, 4.0
    elif "sfu_tanh" in ops:
        k_act, absorbed_arith = 1, 3.0
    elif "sfu_exp2" in ops and "sfu_rcp" in ops:
        k_act, absorbed_arith = 1, 1.0
    elif n_sfu >= 0.5:
        k_act, absorbed_arith = 1, 0.0
    else:
        k_act, absorbed_arith = 0, 0.0

    k_combine = max(0, num_read_sources - 1)
    rem_arith = max(0.0, n_arith - absorbed_arith - float(k_combine))
    if k_act > 0:
        k_extra = min(4, int(round(rem_arith / 1.15)))
    elif k_combine > 0:
        div_c = 1.0 if n_arith <= 3.0 else 1.35
        k_extra = min(4, int(round(rem_arith / div_c)))
    else:
        k_extra = min(4, int(round(n_arith)))

    k_cvt = 1 if n_cvt >= 0.5 else 0
    k_total = max(1, min(6, k_act + k_combine + k_extra + k_cvt))
    return k_total, False
