"""ATen TensorIterator 32 位有符号字节偏移判定、维度折叠与递归二分切片模块。

物理与软件栈机制：
1. GPU 逐元素与归约内核默认使用 32 位有符号整数计算字节偏移以节省寄存器与整数算术开销；
2. 当总元素数超出 2^31 - 1，或任一操作数的最大字节跨度
   1 + sum_d (shape[d] - 1) * |stride_bytes[d]| 超出 2^31 - 1 时，单次内核无法安全使用 32 位偏移；
3. TensorIterator 先对全部操作数均连续相邻的维度执行无损折叠 (coalesce_dimensions)，
   再沿字节跨度最大的维度递归二分 (SplitUntil32Bit: left = N // 2, right = N - left)，
   直至每个子分片均可使用 32 位有符号索引独立发射内核。
"""

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Tuple

INT32_MAX_BYTE_OFFSET: int = (1 << 31) - 1


@dataclass(frozen=True)
class TensorIteratorOperand:
    """参与 TensorIterator 联合迭代的单个输入或输出操作数物理布局描述。"""

    shape: Tuple[int, ...]
    strides_elems: Tuple[int, ...]
    elem_bytes: int
    base_alignment_bytes: int = 128


@dataclass(frozen=True)
class TensorIteratorSlice:
    """经维度折叠与 32 位索引递归二分后的单个子内核迭代分片。"""

    shape: Tuple[int, ...]
    operand_strides_elems: Tuple[Tuple[int, ...], ...]
    operand_align_bytes: Tuple[int, ...]
    operand_byte_offsets: Tuple[int, ...]
    numel: int
    broke_inner_contiguity: bool = False


def _broadcast_operand_to_iter_shape(
    iter_shape: Sequence[int],
    op: TensorIteratorOperand,
) -> Tuple[int, ...]:
    """将操作数步幅按广播规则对齐到联合迭代形状，单元素维步幅归零（返回外到内顺序的元素步幅）。"""
    ndim = len(iter_shape)
    op_ndim = len(op.shape)
    pad = ndim - op_ndim
    aligned_strides: List[int] = []
    for i in range(ndim):
        it_sz = max(1, int(iter_shape[i]))
        if i < pad or it_sz <= 1:
            aligned_strides.append(0)
            continue
        op_idx = i - pad
        op_sz = int(op.shape[op_idx])
        st_val = int(op.strides_elems[op_idx]) if op_idx < len(op.strides_elems) else 0
        aligned_strides.append(0 if op_sz <= 1 else st_val)
    return tuple(aligned_strides)


def _reorder_non_degenerate_dims(
    c_shape: List[int],
    c_strides_b: List[List[int]],
) -> None:
    """按 TensorIteratorBase::reorder_dimensions 稳定插入排序将小字节步幅轴排至内层。"""
    ndim = len(c_shape)
    num_ops = len(c_strides_b)

    def _should_swap(dim0: int, dim1: int) -> bool:
        if any((c_strides_b[op_i][dim0] == 0) != (c_strides_b[op_i][dim1] == 0) for op_i in range(num_ops)):
            return False
        for op_idx in range(num_ops):
            s0 = abs(c_strides_b[op_idx][dim0])
            s1 = abs(c_strides_b[op_idx][dim1])
            if s0 == 0 and s1 == 0:
                continue
            if s0 < s1:
                return False
            if s0 > s1:
                return True
            if c_shape[dim0] > c_shape[dim1]:
                return True
        return False

    for i in range(1, ndim):
        dim1 = i
        for dim0 in range(i - 1, -1, -1):
            if _should_swap(dim0, dim1):
                c_shape[dim0], c_shape[dim1] = c_shape[dim1], c_shape[dim0]
                for op_idx in range(num_ops):
                    c_strides_b[op_idx][dim0], c_strides_b[op_idx][dim1] = (
                        c_strides_b[op_idx][dim1],
                        c_strides_b[op_idx][dim0],
                    )
                dim1 = dim0
            else:
                break


def coalesce_tensor_iterator_dims(
    iter_shape: Sequence[int],
    operands: Sequence[TensorIteratorOperand],
    *,
    reorder: bool = True,
) -> Tuple[Tuple[int, ...], Tuple[Tuple[int, ...], ...]]:
    """按 ATen TensorIteratorBase::reorder_dimensions + coalesce_dimensions 折叠连续相邻维度（返回内到外顺序）。"""
    if any(int(d) < 0 for d in iter_shape):
        raise ValueError(f"Negative dimension in TensorIterator shape: {iter_shape}")
    if not iter_shape:
        return (1,), tuple((0,) for _ in operands)
    if any(int(d) == 0 for d in iter_shape):
        return (0,), tuple((0,) for _ in operands)

    aligned = [_broadcast_operand_to_iter_shape(iter_shape, op) for op in operands]
    # 转为 ATen 内部的内到外（快轴在前，慢轴在后）顺序
    rev_shape = [int(d) for d in reversed(iter_shape)]
    rev_strides_b = [
        [int(st) * max(1, int(op.elem_bytes)) for st in reversed(st_t)]
        for st_t, op in zip(aligned, operands)
    ]

    # 先剔除尺寸为 1 的退化轴（保留至少 1 维）
    kept_indices = [d for d, sz in enumerate(rev_shape) if sz > 1]
    if not kept_indices:
        return (1,), tuple((0,) for _ in operands)

    c_shape = [rev_shape[d] for d in kept_indices]
    c_strides_b = [[op_sb[d] for d in kept_indices] for op_sb in rev_strides_b]

    if len(c_shape) <= 1:
        return tuple(c_shape), tuple(tuple(sb) for sb in c_strides_b)

    if reorder:
        _reorder_non_degenerate_dims(c_shape, c_strides_b)

    prev_dim = 0
    for dim in range(1, len(c_shape)):
        can_merge = True
        for op_idx in range(len(operands)):
            sb0 = c_strides_b[op_idx][prev_dim]
            sb1 = c_strides_b[op_idx][dim]
            if sb0 == 0 and sb1 == 0:
                continue
            if c_shape[prev_dim] * sb0 != sb1:
                can_merge = False
                break
        if can_merge:
            c_shape[prev_dim] *= c_shape[dim]
        else:
            prev_dim += 1
            if prev_dim != dim:
                c_shape[prev_dim] = c_shape[dim]
                for op_idx in range(len(operands)):
                    c_strides_b[op_idx][prev_dim] = c_strides_b[op_idx][dim]

    final_ndim = prev_dim + 1
    return (
        tuple(c_shape[:final_ndim]),
        tuple(tuple(sb[:final_ndim]) for sb in c_strides_b),
    )


def can_use_32bit_indexing_raw(
    rev_shape: Sequence[int],
    rev_strides_bytes: Sequence[Sequence[int]],
) -> bool:
    """精确执行 TensorIteratorBase::can_use_32bit_indexing 有符号 32 位上限判定。"""
    numel = math.prod((max(0, int(d)) for d in rev_shape), start=1)
    if numel > INT32_MAX_BYTE_OFFSET:
        return False
    if numel == 0:
        return True
    for op_sb in rev_strides_bytes:
        max_offset = 1
        for sz, sb in zip(rev_shape, op_sb):
            max_offset += (int(sz) - 1) * abs(int(sb))
        if max_offset > INT32_MAX_BYTE_OFFSET:
            return False
    return True


def can_use_32bit_indexing(
    iter_shape: Sequence[int],
    operands: Sequence[TensorIteratorOperand],
) -> bool:
    """判定给定迭代形状与操作数集合在单次内核启动下是否满足 32 位字节偏移上限。"""
    if any(int(d) < 0 for d in iter_shape):
        raise ValueError(f"Negative dimension in TensorIterator shape: {iter_shape}")
    if any(int(d) == 0 for d in iter_shape):
        return True
    c_shape, c_sb = coalesce_tensor_iterator_dims(iter_shape, operands)
    return can_use_32bit_indexing_raw(c_shape, c_sb)


def get_dim_to_split(
    rev_shape: Sequence[int],
    rev_strides_bytes: Sequence[Sequence[int]],
) -> Optional[int]:
    """按 TensorIteratorBase::get_dim_to_split 从最外层向最内层定位最大字节跨度待切分维度。"""
    max_extent = -1
    dim_to_split: Optional[int] = None
    for dim in range(len(rev_shape) - 1, -1, -1):
        size = int(rev_shape[dim])
        if size <= 1:
            continue
        for op_sb in rev_strides_bytes:
            extent = (size - 1) * abs(int(op_sb[dim]))
            if extent > max_extent:
                max_extent = extent
                dim_to_split = dim
        if dim_to_split is None:
            dim_to_split = dim
            max_extent = 0
    return dim_to_split


def split_tensor_iterator_32bit(
    iter_shape: Sequence[int],
    operands: Sequence[TensorIteratorOperand],
    *,
    coalesce: bool = True,
) -> List[TensorIteratorSlice]:
    """还原 TensorIterator::with_32bit_indexing 递归二分过程并返回有序子内核分片列表。"""
    if any(int(d) < 0 for d in iter_shape):
        raise ValueError(f"Negative dimension in TensorIterator shape: {iter_shape}")
    if not iter_shape or any(int(d) == 0 for d in iter_shape):
        eb_tup = tuple(max(1, int(op.base_alignment_bytes)) for op in operands)
        return [
            TensorIteratorSlice(
                shape=tuple(int(d) for d in iter_shape),
                operand_strides_elems=tuple(() for _ in operands),
                operand_align_bytes=eb_tup,
                operand_byte_offsets=tuple(0 for _ in operands),
                numel=1 if not iter_shape else 0,
            )
        ]

    if coalesce:
        base_rev_shape, base_rev_sb = coalesce_tensor_iterator_dims(iter_shape, operands)
    else:
        aligned = [_broadcast_operand_to_iter_shape(iter_shape, op) for op in operands]
        base_rev_shape = tuple(int(d) for d in reversed(iter_shape))
        base_rev_sb = tuple(
            tuple(int(st) * max(1, int(op.elem_bytes)) for st in reversed(st_t))
            for st_t, op in zip(aligned, operands)
        )

    elem_bytes_list = [max(1, int(op.elem_bytes)) for op in operands]
    base_aligns = [max(1, int(op.base_alignment_bytes)) for op in operands]
    out_slices: List[TensorIteratorSlice] = []

    def _recurse(
        cur_shape: Tuple[int, ...],
        cur_offsets_b: Tuple[int, ...],
        split_inner_while_outer_gt1: bool,
    ) -> None:
        if can_use_32bit_indexing_raw(cur_shape, base_rev_sb):
            outer_to_inner_shape = tuple(reversed(cur_shape))
            op_strides_elems = tuple(
                tuple(int(sb) // eb for sb in reversed(op_sb))
                for op_sb, eb in zip(base_rev_sb, elem_bytes_list)
            )
            op_aligns = tuple(
                math.gcd(ba, abs(off_b)) if off_b != 0 else ba
                for ba, off_b in zip(base_aligns, cur_offsets_b)
            )
            out_slices.append(
                TensorIteratorSlice(
                    shape=outer_to_inner_shape,
                    operand_strides_elems=op_strides_elems,
                    operand_align_bytes=op_aligns,
                    operand_byte_offsets=cur_offsets_b,
                    numel=math.prod(outer_to_inner_shape, start=1),
                    broke_inner_contiguity=split_inner_while_outer_gt1,
                )
            )
            return

        dim = get_dim_to_split(cur_shape, base_rev_sb)
        if dim is None or cur_shape[dim] <= 1:
            if not coalesce:
                out_slices.extend(split_tensor_iterator_32bit(iter_shape, operands, coalesce=True))
                return
            raise ValueError(f"Unable to split TensorIterator shape {cur_shape} to fit 32-bit byte offset")

        full_sz = cur_shape[dim]
        left_sz = full_sz // 2
        right_sz = full_sz - left_sz
        broke_inner = split_inner_while_outer_gt1 or (
            dim == 0 and any(cur_shape[upper] > 1 for upper in range(1, len(cur_shape)))
        )

        left_shape = cur_shape[:dim] + (left_sz,) + cur_shape[dim + 1 :]
        right_shape = cur_shape[:dim] + (right_sz,) + cur_shape[dim + 1 :]
        right_offsets = tuple(
            off_b + left_sz * int(op_sb[dim])
            for off_b, op_sb in zip(cur_offsets_b, base_rev_sb)
        )
        _recurse(left_shape, cur_offsets_b, broke_inner)
        _recurse(right_shape, right_offsets, broke_inner)

    _recurse(base_rev_shape, tuple(0 for _ in operands), False)
    return out_slices
